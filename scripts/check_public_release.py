"""Validate the disclosure boundaries of the public source distribution."""
from pathlib import Path
from hashlib import sha256
import ast
import csv
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    'inputs/pr_unitprice_public.xlsx': '2808e8e3fbfb06c87e835b9fa714661429bb8ed408a99f8513232c3247211edb',
    'inputs/sl-pr_4.0.csv': 'cfb5786f6003ef9d6197f54cb0b3a1287009497c88e4cf9fcd1e6cbed2fa0ceb',
}

def main():
    for name, expected in EXPECTED.items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == expected, f'Public input changed: {name}'
    with (ROOT / 'inputs/sl-pr_4.0.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == 1 and len(rows[0]) == 28, 'The dataset must contain only its 28 column headers.'
    workbook = openpyxl.load_workbook(ROOT / 'inputs/pr_unitprice_public.xlsx', data_only=False)
    assert not workbook._external_links, 'External workbook links are not allowed.'
    for sheet in workbook:
        headers = [cell.value for cell in sheet[1]]
        price_index = headers.index('Unit price')
        for row in sheet.iter_rows(min_row=2):
            assert row[price_index].value in (None, '', '*'), 'An unmasked price was found.'
            assert all(cell.data_type != 'f' and cell.comment is None for cell in row), 'Unexpected formula or comment.'
    workbook.close()
    for path in (ROOT / 'scripts').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    for name in ('tables', 'models', 'cache', 'logs', 'figures', 'baseline'):
        assert not (ROOT / name).exists(), f'Private or generated directory is present: {name}'
    allowed_root = {'README.md', 'DATA_AVAILABILITY.md', '.gitignore', 'RELEASE_NOTES.md'}
    for path in ROOT.iterdir():
        assert path.name in allowed_root | {'scripts', 'inputs', '.git'}, f'Unexpected release entry: {path.name}'
    assert {p.name for p in (ROOT / 'inputs').iterdir()} == {'sl-pr_4.0.csv', 'pr_unitprice_public.xlsx'}
    print('PASS: header-only dataset, unchanged masked price sample, Python syntax, and public release boundaries.')

if __name__ == '__main__':
    main()
