from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yq_analysis.stock.strategy.strategy_002 import main


if __name__ == "__main__":
    main()
