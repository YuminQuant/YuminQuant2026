"""XNZQ stock-preserving adversarial feature transform and GRU return model."""
from pathlib import Path
from time import perf_counter

import numpy as np

from yq_ml_alpha.data.training_sections import labeled_sections, materialize_sections
from yq_ml_alpha.features.gan_gru_daily import COLUMNS, PATH_COLUMNS, GanGruDailyProvider
from yq_ml_alpha.models.adversarial import frozen_critics
from yq_ml_alpha.models.daily_sequence_model import DailySequenceAlphaModel, full_date_ic_loss
from yq_ml_alpha.models.torch_support import _cpu_state_dict, _device, _diagnostics, _set_seed, _torch_modules
from yq_ml_alpha.output import artifact_io


def _params(raw):
    params = dict(raw)
    for key in ("sequence_length", "generator_hidden", "generator_layers", "gru_hidden", "gru_layers",
                "gan_batch_size", "gan_epochs", "gan_patience", "batch_size", "epochs", "patience"):
        if type(params[key]) is not int or params[key] < 1:
            raise ValueError(f"GAN–GRU {key} must be a positive integer")
    for key in ("mask_probability", "clean_fraction", "gan_validation_fraction"):
        if not 0 < params[key] < 1:
            raise ValueError(f"GAN–GRU {key} must be in (0, 1)")
    for key in ("max_correction", "generator_lr", "discriminator_lr", "lr", "eps", "grad_clip",
                "reconstruction_weight", "path_weight", "adv_weight"):
        if not np.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"GAN–GRU {key} must be finite and positive")
    return params


def _network(torch, nn, params):
    width = len(COLUMNS)

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = params["generator_hidden"]
            self.encoder = nn.LSTM(2 * width, hidden, params["generator_layers"], batch_first=True)
            self.correction = nn.Linear(hidden, width)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)

        def forward(self, clean, visible):
            value = clean.masked_fill(~visible, 0)
            sequence, _ = self.encoder(torch.cat((value, visible.to(value.dtype)), dim=-1))
            residual = self.correction(sequence)
            # Anchor observed inputs but allow masked inputs to be reconstructed from their context.
            return torch.where(visible, value + params["max_correction"] * residual.tanh(), residual)

    class Returns(nn.Module):
        def __init__(self):
            super().__init__()
            self.generator = Generator()
            hidden = params["gru_hidden"]
            self.gru = nn.GRU(width, hidden, params["gru_layers"], batch_first=True)
            head, narrow = params["head_widths"]
            self.head = nn.Sequential(nn.Linear(hidden, head), nn.GELU(), nn.Linear(head, narrow), nn.GELU(),
                                      nn.Linear(narrow, narrow), nn.GELU(), nn.Linear(narrow, 1))

        def transform(self, values):
            observed = torch.isfinite(values)
            return self.generator(values, observed).masked_fill(~observed, 0)

        def forward(self, transformed):
            return self.head(self.gru(transformed)[1][-1]).squeeze(-1)

    return Returns()


def _discriminator(torch, nn, params):
    first, second = params["discriminator_channels"]

    class Discriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.score = nn.Sequential(
                nn.Conv2d(2, first, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
                nn.Conv2d(first, second, 3, stride=2, padding=1), nn.LeakyReLU(0.2),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(second * 4, 1),
            )

        def forward(self, values, observed):
            return self.score(torch.stack((values.masked_fill(~observed, 0), observed.to(values.dtype)), dim=1))

    return Discriminator()


def _masked_mse(torch, predicted, target, mask):
    residual = (predicted - target).masked_fill(~mask, 0)
    return residual.square().sum() / mask.sum().clamp_min(1)


def _fidelity_losses(torch, generated, original, observed):
    reconstruction = _masked_mse(torch, generated, original, observed)
    # Compare adjacent relative movements of adjusted close, volume, and traded amount.
    paths = observed[:, :, PATH_COLUMNS]
    consecutive = paths[:, 1:] & paths[:, :-1]
    predicted_delta = generated[:, :, PATH_COLUMNS].diff(dim=1)
    original_delta = original[:, :, PATH_COLUMNS].diff(dim=1)
    return reconstruction, _masked_mse(torch, predicted_delta, original_delta, consecutive)


def _target(frame, label):
    return frame[label].to_numpy(dtype=np.float32, na_value=np.nan)


class GanGruAlphaModel(DailySequenceAlphaModel):
    @staticmethod
    def make_feature_provider(config):
        if config.features.type != "gan_gru_daily":
            raise ValueError("GAN–GRU requires daily market instruments")
        return GanGruDailyProvider(config)

    def _gan_pass(self, torch, inputs, dates, device, rng, discriminator, optimizers=None):
        from torch.nn.functional import softplus

        generator = self.model.generator
        training = optimizers is not None
        generator.train(training)
        discriminator.train(training)
        mask_rng = None if training else torch.Generator(device=device).manual_seed(self.params["seed"])
        metrics = torch.zeros(4, device=device)
        count = 0
        with torch.set_grad_enabled(training):
            for date in dates:
                values = inputs[date]
                rows = rng.permutation(len(values)) if training else np.arange(len(values))
                batch_size = self.params["gan_batch_size"]
                for start in range(0, len(rows), batch_size):
                    sample = torch.from_numpy(values[rows[start:start + batch_size]]).to(device)
                    observed = torch.isfinite(sample)
                    original = sample.masked_fill(~observed, 0)
                    corrupt = torch.rand((len(sample), 1, 1), device=device, generator=mask_rng)
                    mask = torch.rand(sample.shape, device=device, generator=mask_rng) < self.params["mask_probability"]
                    visible = observed & ~(mask & (corrupt >= self.params["clean_fraction"]))
                    generated = generator(original, visible)
                    reconstruction, path = _fidelity_losses(torch, generated, original, observed)
                    disc_loss = original.new_zeros(())
                    adv = original.new_zeros(())
                    if training:
                        gen_optimizer, disc_optimizer = optimizers
                        disc_optimizer.zero_grad(set_to_none=True)
                        disc_loss = (softplus(-discriminator(original, observed)).mean()
                                     + softplus(discriminator(generated.detach(), observed)).mean()) / 2
                        disc_loss.backward()
                        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), self.params["grad_clip"],
                                                       error_if_nonfinite=True)
                        disc_optimizer.step()
                        gen_optimizer.zero_grad(set_to_none=True)
                        with frozen_critics([discriminator]):
                            adv = softplus(-discriminator(generated, observed)).mean()
                            loss = (self.params["reconstruction_weight"] * reconstruction
                                    + self.params["path_weight"] * path + self.params["adv_weight"] * adv)
                            loss.backward()
                        torch.nn.utils.clip_grad_norm_(generator.parameters(), self.params["grad_clip"],
                                                       error_if_nonfinite=True)
                        gen_optimizer.step()
                    metrics += torch.stack((reconstruction, path, adv, disc_loss)).detach() * len(sample)
                    count += len(sample)
        if not count or not torch.isfinite(metrics).all():
            raise ValueError("GAN–GRU pretraining requires finite losses and available stock windows")
        return (metrics / count).tolist()

    def _pretrain(self, torch, nn, inputs, dates, device, rng, context):
        count = max(1, int(np.ceil(len(dates) * self.params["gan_validation_fraction"])))
        fit, valid = dates[:-count], dates[-count:]
        if not fit:
            raise ValueError("GAN–GRU needs a chronological pretraining holdout inside the training window")
        generator = self.model.generator
        discriminator = _discriminator(torch, nn, self.params).to(device)
        optimizers = (torch.optim.Adam(generator.parameters(), lr=self.params["generator_lr"]),
                      torch.optim.Adam(discriminator.parameters(), lr=self.params["discriminator_lr"]))
        best_loss, best_epoch, state = float("inf"), 0, None
        for epoch in range(1, self.params["gan_epochs"] + 1):
            started = perf_counter()
            reconstruction, path, adv, disc = self._gan_pass(
                torch, inputs, rng.permutation(fit), device, rng, discriminator, optimizers,
            )
            val_reconstruction, val_path, *_ = self._gan_pass(torch, inputs, valid, device, rng, discriminator)
            loss = self.params["reconstruction_weight"] * val_reconstruction + self.params["path_weight"] * val_path
            if loss < best_loss:
                best_loss, best_epoch, state = loss, epoch, _cpu_state_dict(generator)
            self._log(context, stage="generator", epoch=epoch, train_reconstruction=reconstruction,
                      train_path=path, train_adversarial=adv, train_discriminator=disc,
                      valid_reconstruction=val_reconstruction, valid_path=val_path,
                      valid_loss=loss, elapsed_seconds=perf_counter() - started)
            if epoch - best_epoch >= self.params["gan_patience"]:
                break
        generator.load_state_dict(state)
        generator.eval().requires_grad_(False)
        return best_epoch, best_loss, len(fit), len(valid)

    def _log(self, context, **row):
        self.loss_history.append(dict(window_id=context.artifact_dir.name, **row))
        if _diagnostics(context)["print_epoch"]:
            print("gan-gru " + " ".join(f"{key}={value}" for key, value in row.items()), flush=True)

    def _transform_sections(self, torch, inputs, sections, device):
        generated = {}
        with torch.no_grad():
            for date, (_, observed, _) in sections.items():
                values = inputs.pop(date)
                indices = np.flatnonzero(observed)
                result = np.empty((len(indices), *values.shape[1:]), dtype=np.float32)
                size = self.params["gan_batch_size"]
                for start in range(0, len(indices), size):
                    part = slice(start, start + size)
                    batch = torch.from_numpy(values[indices[part]]).to(device)
                    result[part] = self.model.transform(batch).cpu().numpy()
                generated[date] = result
        return generated

    def _return_pass(self, torch, generated, targets, dates, device, optimizer=None):
        training = optimizer is not None
        self.model.gru.train(training)
        self.model.head.train(training)
        total = torch.zeros((), device=device)
        with torch.set_grad_enabled(training):
            for date in dates:
                if training:
                    optimizer.zero_grad(set_to_none=True)
                values = torch.from_numpy(generated[date])
                score = torch.cat([self.model(batch.to(device)) for batch in values.split(self.params["batch_size"])])
                target = torch.from_numpy(targets[date]).to(device)
                loss = full_date_ic_loss(score, target, self.params["eps"]) - 1
                if training:
                    loss.backward()
                    parameters = (*self.model.gru.parameters(), *self.model.head.parameters())
                    torch.nn.utils.clip_grad_norm_(parameters, self.params["grad_clip"], error_if_nonfinite=True)
                    optimizer.step()
                total += loss.detach()
        ic = -float(total / len(dates))
        if not np.isfinite(ic):
            raise ValueError("GAN–GRU requires finite date-wise Pearson IC")
        return ic

    def fit_bundle(self, train, valid, context):
        torch, nn = _torch_modules()
        params = self.params = _params(context.model_params)
        self.feature_columns = list(train.feature_columns)
        self.input_dim = len(self.feature_columns)
        if (self.feature_columns != COLUMNS or train.frame.empty or valid.frame.empty
                or train.frame.trade_date.max() >= valid.frame.trade_date.min() or context.model_search):
            raise ValueError("GAN–GRU needs the defined inputs and chronological training and validation dates")
        train_source, valid_source = self._source(train), self._source(valid)
        _set_seed(torch, params["seed"])
        rng = np.random.default_rng(params["seed"])
        device = _device(torch, params["device"])
        self.model = _network(torch, nn, params).to(device)
        self.loss_history = []
        train_sections = labeled_sections(train, context.label_column, _target, eps=params["eps"])
        valid_sections = labeled_sections(valid, context.label_column, _target, eps=params["eps"])
        if not train_sections or not valid_sections:
            raise ValueError("GAN–GRU requires usable date cross-sections in both supervised splits")
        train_inputs = materialize_sections(train.frame.groupby("trade_date", sort=True).ts_code, train_source.get)
        gan_epoch, gan_loss, gan_train_dates, gan_valid_dates = self._pretrain(
            torch, nn, train_inputs, list(train_inputs), device, rng, context,
        )
        for date in set(train_inputs).difference(train_sections):
            del train_inputs[date]
        started = perf_counter()
        generated_train = self._transform_sections(torch, train_inputs, train_sections, device)
        # Assemble and encode supervised validation once, after GAN selection.
        val_inputs = materialize_sections(
            ((date, frame.ts_code) for date, (frame, _, _) in valid_sections.items()), valid_source.get,
        )
        generated_valid = self._transform_sections(torch, val_inputs, valid_sections, device)
        generation_seconds = perf_counter() - started
        if _diagnostics(context)["print_epoch"]:
            print(f"gan-gru cached generated train_dates={len(generated_train)} "
                  f"valid_dates={len(generated_valid)} elapsed_seconds={generation_seconds:.2f}", flush=True)
        targets_train = {date: values for date, (_, _, values) in train_sections.items()}
        targets_valid = {date: values for date, (_, _, values) in valid_sections.items()}
        parameters = (*self.model.gru.parameters(), *self.model.head.parameters())
        optimizer = torch.optim.Adam(parameters, lr=params["lr"])
        best_ic, best_epoch, state = -float("inf"), 0, None
        for epoch in range(1, params["epochs"] + 1):
            started = perf_counter()
            train_ic = self._return_pass(
                torch, generated_train, targets_train, rng.permutation(list(generated_train)), device, optimizer,
            )
            valid_ic = self._return_pass(torch, generated_valid, targets_valid, list(generated_valid), device)
            if valid_ic > best_ic:
                best_ic, best_epoch = valid_ic, epoch
                state = (_cpu_state_dict(self.model.gru), _cpu_state_dict(self.model.head))
            self._log(context, stage="returns", epoch=epoch, train_ic=train_ic, valid_ic=valid_ic,
                      elapsed_seconds=perf_counter() - started)
            if epoch - best_epoch >= params["patience"]:
                break
        self.model.gru.load_state_dict(state[0])
        self.model.head.load_state_dict(state[1])
        self.model.to("cpu").eval()
        self.model_info = dict(
            window_id=context.artifact_dir.name, params=params, gan_best_epoch=gan_epoch,
            gan_validation_loss=gan_loss, gan_train_dates=gan_train_dates, gan_valid_dates=gan_valid_dates,
            best_epoch=best_epoch, best_valid_ic=best_ic, train_dates=len(generated_train),
            valid_dates=len(generated_valid), generation_seconds=generation_seconds,
        )

    def _scores(self, torch, bundle, date, frame, device, *, training):
        values = torch.from_numpy(self._inputs(bundle, date, frame))
        return torch.cat([self.model(self.model.transform(batch.to(device)))
                          for batch in values.split(self.params["gan_batch_size"])])

    def save(self, path):
        path = Path(path)
        artifact_io.mkdir(path.parent, parents=True, exist_ok=True)
        artifact_io.torch_save(dict(kind="gan_gru_daily", version=1, params=self.params,
                                    feature_columns=self.feature_columns, state_dict=_cpu_state_dict(self.model),
                                    model_info=self.model_info, loss_history=self.loss_history), path)

    @classmethod
    def load(cls, path):
        torch, nn = _torch_modules()
        saved = artifact_io.torch_load(Path(path), map_location="cpu")
        if saved.get("kind") != "gan_gru_daily" or saved.get("version") != 1 or saved["feature_columns"] != COLUMNS:
            raise ValueError("unsupported GAN–GRU checkpoint")
        instance = cls()
        instance.params = _params(saved["params"])
        instance.feature_columns = saved["feature_columns"]
        instance.input_dim = len(COLUMNS)
        instance.model = _network(torch, nn, instance.params)
        instance.model.load_state_dict(saved["state_dict"])
        instance.model.generator.requires_grad_(False)
        instance.model.eval()
        instance.model_info, instance.loss_history = saved["model_info"], saved["loss_history"]
        return instance
