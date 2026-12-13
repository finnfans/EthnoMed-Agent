import argparse
import json
from pathlib import Path
from metrics import manual_summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input', required=True, type=Path)
    args=p.parse_args()
    rows=[json.loads(line) for line in args.input.read_text(encoding='utf-8').splitlines() if line.strip()]
    report=manual_summary(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    dest=args.input.with_name('manual_scores.json')
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('人工复核统计写入：', dest)
    print('注意：null 为未审核，不能自动计为通过；只报告人工实际审核的分母。')

if __name__=='__main__':
    main()
