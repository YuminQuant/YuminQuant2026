from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yq_analysis.future.strategy.intraday import main


if __name__ == "__main__":
    main()
