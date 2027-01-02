"""Offline comparison of account PnL and same-entry exit diagnostics."""
import json


def report(summary, curves, models, dates, scopes):
    payload = json.dumps(dict(models=models, dates=dates, scopes=scopes, curves=curves),
                         ensure_ascii=False, allow_nan=False)
    stats = summary.to_json(orient="records", force_ascii=False, double_precision=7)
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定持仓与信号退出</title><style>
body{background:#edf3f5;color:#123549;font:15px/1.7 system-ui;margin:auto;max-width:1350px;padding:20px}
header,section{background:white;border-radius:12px;padding:22px;margin:12px 0}header{background:#103543;color:white}
h1,h2{margin:4px 0 10px}select,button{font:inherit;padding:6px;margin:3px}
table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap;text-align:right}
td,th{padding:7px;border-bottom:1px solid #dfebec}th{background:#e3f0f2;position:sticky;top:0}
.scroll{overflow:auto;max-height:670px}tr:hover{background:#f4f6fa}svg{min-width:720px;width:100%}
small{font-size:13px}#legend{display:flex;gap:18px;flex-wrap:wrap}p{max-width:1060px}
</style><main><header><small>2026 H1 固定模型 · 01/05 — 12/08 · 225 个交易日</small>
<h1>五分钟预测，该持有多久？</h1>四组模型 × 六种退出机制。Signal 使用 001 实际账户，固定期限使用 002 独立账户。</header>
<section><select id="scope"></select><select id="period"></select><select id="model"></select>
<p>范围与阶段控制下方绩效表，模型控制全期曲线和期限矩阵。金额按人民币元计算。H05 至 H60 按合约实际分钟线计时，尾盘优先清仓，封板或成交量不足会延迟。</p>
<h2>可执行账户 · 扣费后净额</h2><div id="matrix" class="scroll"></div>
<p id="effect"></p><h2>全期累计净额（万元）</h2><div id="legend"></div><div class="scroll"><svg id="chart" viewBox="0 0 1120 320"></svg></div></section>
<section><h2>账户拆解</h2><div id="account" class="scroll"></div>
<p>组合按 1 亿元基准和 240 日年化，品种及板块为账户内贡献。净额按交易日盯市，交易统计按已平仓的开仓日归属。提前和延迟按实际持有根数与目标比较。区间为配对日期使用相同抽样索引、连续五日循环分块 2,000 次的单组 95% 区间。</p></section>
<section><h2>固定 001 的每笔真实开仓</h2><div id="pair" class="scroll"></div>
<p>与同一批 Signal 开仓的实际盈亏逐笔比较，独立计算每笔的平仓价、手续费、价差和滑点。允许假想持仓重叠，不共享资金或交易量。未能在样本内平仓的交易排除并计数。准时样本排除提前强平和延迟成交。不能将这些金额当作可执行账户收益。</p></section>
<section><h2>稳健性与期限选择</h2><div id="risk" class="scroll"></div>
<p>剔除日按净额排序，费用倍数情景保持成交路径不变。时段筛选后按剩余日序列计算。最优期限按上半年净额选择，下半年沿用。对比区间只有一年，分板块与全品种间的差异还包含超参数差异。</p>
<h2>全期板块与品种矩阵</h2><div class="scroll" id="heat"></div></section>
<section><h2>口径</h2>开仓阈值使用过去五个交易日各自 P1、P99 的均值，下一根开盘执行。Signal 在多头低于 P3、空头高于 P97 时退出。固定持仓期间不反手，不加仓。成本包含日度手续费、单边价差 0.5 tick 与滑点 0.1 tick。尾部 bp 为所有越线分钟的方向毛收益，包含重复触发。Signal 的预测诊断使用 5 根收益。全期独立按每组净额排名只作事后描述。</section>
</main><script>const data=""" + payload + """, rows=""" + stats + """;
const $=id=>document.getElementById(id),labels=['A 全品种 IC','B 板块 IC','C 全品种 MSE','D 板块 MSE'],hs=['H05','H10','H15','H30','H60','Signal'],colors=['#2a5fa1','#9f55b0','#bb691b','#138068','#cb3541','#132633'];
const fmt=(x,d=2)=>x==null?'—':typeof x==='number'?x.toLocaleString('zh-CN',{maximumFractionDigits:d,minimumFractionDigits:d}):x;
const opt=(v,l)=>'<option value="'+v+'">'+l+'</option>';
const index=new Map(rows.map(r=>[[r.scope,r.model,r.sample,r.horizon].join('|'),r]));
function table(id,headers,body,heat=false){
 $(id).innerHTML='<table><thead><tr>'+headers.split(' ').map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr>'+r.map((x,j)=>'<td style="'+(heat&&j>0&&j<7?'background:'+(x>0?'#fae6df':'#e2f3e9'):'')+'">'+fmt(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
$('scope').innerHTML=data.scopes.map(k=>opt(k,k==='ALL'?'全账户':k)).join('');
$('model').innerHTML=labels.map((l,i)=>opt(i,l)).join('');
function periods(){
 const old=$('period').value,arr=[['full','全期'],['H1','上半年'],['H2','7 月起']];
 if(['ALL','AG','AU','PrecMet'].includes($('scope').value))arr.push(['before','事件前'],['event','1/28 至 2/10'],['after','2/11 起'],['without_event','剔除事件期']);
 $('period').innerHTML=arr.map(a=>opt(...a)).join('');$('period').value=arr.some(a=>a[0]===old)?old:'full';render()
}
function render(){
 const scope=$('scope').value,m=+$('model').value,phase=$('period').value;
 const get=(h,i=m,k=scope,t=phase)=>index.get([k,data.models[i],t,h].join('|'));
 const all=labels.flatMap((l,i)=>hs.map(h=>[l,h,get(h,i)]));
 const mat=labels.map((l,i)=>[l,...hs.map(h=>get(h,i).net)]);
 mat.push(['交互额',...hs.map(h=>get(h,3).net-get(h,1).net-get(h,2).net+get(h,0).net)]);
 table('matrix','模型 '+hs.join(' '),mat,true);
 $('effect').textContent='交互额 = (D − B) − (C − A)。正值表示改用 MSE 对板块训练的相对改善更大。';
 const pct=x=>x==null?'—':fmt(x*100)+'%';
 table('account','组 退出 净额 毛额 手续费 价差滑点 夏普 回撤 正品种 正月份 开仓笔数 胜率 均值 中位 持仓根数 每根收益 提前 延迟 成本覆盖 PoolIC 日均IC 尾部IC 尾部bp',all.map(([l,h,r])=>[l,h,r.net,r.gross,r.fee,r.slippage,r.sharpe,pct(r.drawdown),pct(r.positive_products),pct(r.positive_months),r.entries,pct(r.win_rate),r.mean_trade,r.median_trade,r.mean_bars,r.per_bar,pct(r.early),pct(r.delayed),r.coverage,fmt(r.pool_ic,4),fmt(r.product_day_ic,4),fmt(r.tail_ic,4),r.tail_bp]));
 table('pair','组 退出 已完成 未完成 固定净额 Signal净额 净差 准时笔数 准时净额 同批Signal 提前 延迟',all.filter(a=>a[1]!=='Signal').map(([l,h,r])=>[l,h,r.paired_n,r.unmatched,r.paired,r.matched_signal,r.paired_diff,r.full_n,r.full_net,r.full_signal,pct(r.paired_early),pct(r.paired_delayed)]));
 table('risk','组 退出 下界 上界 去最佳1日 去最佳3日 去最佳5日 去最差1日 去最差3日 去最差5日 去最佳1品种 去最佳3品种 20日正比 60日正比 费用1.5倍 费用2倍',all.map(([l,h,r])=>[l,h,r.ci_low,r.ci_high,r.ex_best_1,r.ex_best_3,r.ex_best_5,r.ex_worst_1,r.ex_worst_3,r.ex_worst_5,r.ex_product_1,r.ex_product_3,pct(r.rolling_positive_20),pct(r.rolling_positive_60),r.cost150,r.cost200]));
 table('heat','范围 '+hs.join(' ')+' 上半年优选 下半年净额 最短盈利固定期',data.scopes.map(k=>{const best=hs.slice().sort((a,b)=>get(b,m,k,'H1').net-get(a,m,k,'H1').net)[0];return [k,...hs.map(h=>get(h,m,k,'full').net),best,get(best,m,k,'H2').net,hs.slice(0,5).find(h=>get(h,m,k,'full').net>0)||'无']}),true);
 const series=hs.map(h=>data.curves.find(a=>a[0]===scope&&a[1]===m&&a[2]===h)[3]);
 const lo=Math.min(0,...series.flat()),hi=Math.max(0,...series.flat()),X=i=>80+1000*i/(data.dates.length-1),Y=x=>275-245*(x-lo)/(hi-lo||1);
 $('legend').innerHTML=hs.map((h,i)=>'<b style="color:'+colors[i]+'">'+h+' '+fmt(series[i].at(-1)/1e4)+'</b>').join('');
 $('chart').innerHTML=[lo,0,hi].map(v=>'<path d="M80 '+Y(v)+'H1080" stroke="#bed0d8"/><text x="4" y="'+Y(v)+'">'+fmt(v/1e4)+'</text>').join('')+series.map((s,i)=>'<polyline fill="none" stroke-width="2" stroke="'+colors[i]+'" points="'+s.map((v,j)=>X(j)+','+Y(v)).join(' ')+'"/>').join('')+data.dates.map((d,i)=>!i||Math.floor(d/100)!==Math.floor(data.dates[i-1]/100)?'<text x="'+X(i)+'" y="305">'+Math.floor(d/100)%100+'月</text>':'').join('')
}
$('scope').onchange=periods;$('period').onchange=render;$('model').onchange=render;periods()
</script></html>"""
