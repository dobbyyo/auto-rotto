import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가 (app 패키지 import 위해)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
