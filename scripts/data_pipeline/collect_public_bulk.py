"""Thu thập MSD và tài liệu GDSK/Hỏi đáp Bệnh viện RHM theo phạm vi đã chốt; chạy lại để tiếp tục từ cache."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.bulk_public import collect_bvrhm,collect_msd


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",choices=["msd","bvrhm"])
    args=parser.parse_args()
    try:
        result=collect_msd() if args.source=="msd" else collect_bvrhm()
        print(json.dumps({key:value for key,value in result.items() if key not in {"errors","catalog_urls","pending_urls"}},ensure_ascii=False,indent=2))
        return 0 if not result.get("stopped_reason") and not result.get("errors") else 1
    except Exception as exc:
        print(f"Chưa hoàn tất: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
