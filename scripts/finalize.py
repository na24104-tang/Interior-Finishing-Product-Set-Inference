"""Write an English summary of a completed authorized local run."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def main():
    audit = json.loads((ROOT / 'verification_summary.json').read_text(encoding='utf-8'))
    if not audit.get('all_passed'):
        raise RuntimeError('Verification must pass before finalizing the local run.')
    lines = [
        'SL5 eight-project nested LOPO experiment',
        f"Verification: {audit['passed']} passed; {audit['failed']} failed.",
        'Primary contrast: G2 versus independently selected G1-SL-opt.',
        'G4 is a diagnostic branch using the frozen G2 model with reference semantics.',
        'See LOPO8_Summary.xlsx and tables/ for locally generated results.',
        'Local inputs and generated artifacts may contain restricted information.',
        'They are excluded from the public source release.',
    ]
    (ROOT / 'results_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
