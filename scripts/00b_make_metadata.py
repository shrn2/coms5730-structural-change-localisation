"""Write data/metadata.csv (one row per raw recording) and check it against the published design.

File names follow ``<position>cm_<mass>g_Day<d>_600Hz.MAT`` (decimal comma, e.g. ``2,5``; one file,
``60cm_2,5_Day3_600Hz.MAT``, has no ``g``). References are ``0cm_0g_Day<d>``. The metadata is written
explicitly so that every label is auditable; downstream code never parses file names.
"""
from pathlib import Path
import argparse, re, sys
import pandas as pd

PATTERN = re.compile(r'^(\d+)cm_([\d,]+)g?_Day(\d)_600Hz\.MAT$', re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data/raw')
    ap.add_argument('--out', default='data/metadata.csv')
    args = ap.parse_args()
    files = sorted(p for p in Path(args.raw).rglob('*') if p.is_file() and PATTERN.match(p.name))
    rows = []
    for p in files:
        pos, mass, day = PATTERN.match(p.name).groups()
        pos, mass, day = int(pos), float(mass.replace(',', '.')), int(day)
        ref = int(pos == 0 and mass == 0)
        rows.append({
            'file': p.as_posix(),
            'state_id': f'ref_day{day}' if ref else f'p{pos}_m{mass:g}',
            'day': day,
            'position_cm': pd.NA if ref else pos,
            'mass_g': 0.0 if ref else mass,
            'is_reference': ref,
        })
    df = pd.DataFrame(rows)
    df['position_cm'] = df['position_cm'].astype('Int64')
    df = df.sort_values(['is_reference', 'position_cm', 'mass_g', 'day'],
                        ascending=[False, True, True, True]).reset_index(drop=True)
    # ---- design checks (ReadMe + file inventory) ----
    problems = []
    if len(df) != 37:
        problems.append(f'expected 37 recordings, found {len(df)}')
    refs = df[df.is_reference == 1]
    if sorted(refs.day) != [1, 2, 3]:
        problems.append(f'expected one reference per day, found days {sorted(refs.day)}')
    ch = df[df.is_reference == 0]
    counts = ch.groupby('position_cm').size().to_dict()
    if counts != {40: 8, 60: 8, 80: 6, 100: 6, 120: 6}:
        problems.append(f'unexpected states per position: {counts}')
    if ch.duplicated(['position_cm', 'mass_g']).any():
        problems.append('a (position, mass) combination occurs twice')
    if problems:
        print('METADATA CHECK FAILED:\n  ' + '\n  '.join(problems))
        sys.exit(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f'Saved {args.out}: {len(df)} recordings ({len(refs)} references, {len(ch)} mass states)')
    print('States per position:', counts)
    print(pd.crosstab(ch.position_cm, ch.day).to_string())


if __name__ == '__main__':
    main()
