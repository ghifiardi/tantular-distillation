"""Local XLSX and read-only SQLite reader; Python standard library only."""
import base64
import datetime as dt
import io
import json
import math
import os
import pathlib
import posixpath
import re
import sqlite3
import sys
import time
import zipfile
import xml.etree.ElementTree as ET

NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def dataset(name, columns, rows, numeric=None):
    if not columns or len(columns) > 50 or len(set(columns)) != len(columns) or any(not isinstance(c, str) or not c.strip() or len(c) > 100 for c in columns):
        raise ValueError('Use 1–50 unique, nonempty column headers, up to 100 characters.')
    if len(rows) > 10000:
        raise ValueError('Source exceeds 10,000 rows. Connect a smaller table/view or pre-aggregate; no rows were silently dropped.')
    types = []
    for i in range(len(columns)):
        values = [r[i] for r in rows if r[i] is not None]
        is_num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values) and (bool(values) or (numeric and numeric[i]))
        types.append('number' if is_num else 'text')
    clean = []
    for row in rows:
        result = []
        for i, value in enumerate(row):
            if isinstance(value, bytes):
                raise ValueError('Binary database columns are unsupported. Select a table without binary data.')
            if isinstance(value, (int, float)) and (not math.isfinite(value) or (isinstance(value, int) and abs(value) > 9007199254740991)):
                raise ValueError('Numeric value exceeds safe browser precision. Cast identifiers to text or rescale the data.')
            result.append(None if value is None else value if types[i] == 'number' else str(value))
        clean.append(result)
    data = {'name': name[:150], 'columns': columns, 'types': types, 'rows': clean, 'importedAt': dt.datetime.now(dt.timezone.utc).isoformat()}
    if len(json.dumps(data).encode()) > 6000000:
        raise ValueError('Decoded dataset exceeds 6 MB.')
    return data


def workbook(request):
    raw = base64.b64decode(request['file'], validate=True)
    if len(raw) > 5000000:
        raise ValueError('XLSX limit: 5 MB compressed.')
    archive = zipfile.ZipFile(io.BytesIO(raw))
    infos = archive.infolist()
    if len(infos) > 2000 or sum(f.file_size for f in infos) > 20000000 or any(f.flag_bits & 1 for f in infos):
        raise ValueError('Encrypted or oversized XLSX archive. Limit: 20 MB expanded, 2,000 entries.')
    if len({f.filename for f in infos}) != len(infos):
        raise ValueError('Duplicate XLSX archive entries.')
    if any('vbaproject' in f.filename.lower() for f in infos):
        raise ValueError('Macro-enabled workbooks are unsupported. Save as .xlsx first.')

    def xml(path):
        body = archive.read(path)
        if b'<!DOCTYPE' in body.upper() or b'<!ENTITY' in body.upper():
            raise ValueError('XML entities and DTDs are unsupported.')
        return ET.fromstring(body)

    book = xml('xl/workbook.xml')
    rels = {r.attrib['Id']: r for r in xml('xl/_rels/workbook.xml.rels')}
    sheets = list(book.findall('s:sheets/s:sheet', NS))
    names = [s.attrib['name'] for s in sheets]
    selected = request.get('sheet')
    if selected is None:
        return {'sheets': names}
    if selected not in names:
        raise ValueError('Select a worksheet from the workbook.')
    relation = rels[sheets[names.index(selected)].attrib['{' + R + '}id']]
    if relation.attrib.get('TargetMode') == 'External':
        raise ValueError('External worksheet relationships are unsupported.')
    path = posixpath.normpath(posixpath.join('xl', relation.attrib['Target'])) if not relation.attrib['Target'].startswith('/') else relation.attrib['Target'].lstrip('/')
    if not path.startswith('xl/'):
        raise ValueError('Invalid worksheet path.')
    strings = []
    if 'xl/sharedStrings.xml' in archive.namelist():
        strings = [''.join(si.itertext()) if not si.findall('.//s:t', NS) else ''.join(t.text or '' for t in si.findall('.//s:t', NS)) for si in xml('xl/sharedStrings.xml').findall('s:si', NS)]
    styles, dates = [], set(range(14, 23)) | {45, 46, 47}
    if 'xl/styles.xml' in archive.namelist():
        style_xml = xml('xl/styles.xml')
        for fmt in style_xml.findall('s:numFmts/s:numFmt', NS):
            code = re.sub(r'"[^"]*"|\\.|\[[^]]*\]', '', fmt.attrib.get('formatCode', '')).lower()
            if re.search('[ymdhis]', code):
                dates.add(int(fmt.attrib['numFmtId']))
        styles = [int(x.attrib.get('numFmtId', 0)) for x in style_xml.findall('s:cellXfs/s:xf', NS)]
    prop = book.find('s:workbookPr', NS)
    epoch1904 = prop is not None and prop.attrib.get('date1904') in ('1', 'true')
    rows, formula_count = [], 0
    for row in xml(path).findall('s:sheetData/s:row', NS):
        cells = {}
        for cell in row.findall('s:c', NS):
            match = re.fullmatch(r'([A-Z]+)[0-9]+', cell.attrib.get('r', ''))
            if not match:
                raise ValueError('Worksheet cell coordinates are missing or invalid.')
            index = 0
            for char in match[1]:
                index = index * 26 + ord(char) - 64
            if index > 50:
                raise ValueError('Worksheet contains cells beyond the 50-column limit.')
            node = cell.find('s:v', NS)
            value, kind = node.text if node is not None else None, cell.attrib.get('t', 'n')
            if cell.find('s:f', NS) is not None:
                formula_count += 1
                if value is None:
                    raise ValueError('A formula has no cached result. Recalculate and save the workbook in Excel or LibreOffice, then upload again.')
            if kind == 'inlineStr':
                value = ''.join(t.text or '' for t in cell.findall('.//s:t', NS)) or None
            elif kind == 's' and value is not None:
                value = strings[int(value)]
            elif kind == 'e':
                raise ValueError('Worksheet contains an Excel error value: ' + str(value))
            elif kind == 'b' and value is not None:
                value = 'TRUE' if value == '1' else 'FALSE'
            elif kind == 'n' and value is not None:
                value = float(value)
                style = int(cell.attrib.get('s', 0))
                if style < len(styles) and styles[style] in dates:
                    if not epoch1904 and value == 60:
                        raise ValueError('Excel serial date 60 is invalid (1900 leap-year bug).')
                    date = (dt.datetime(1904, 1, 1) if epoch1904 else dt.datetime(1899, 12, 31)) + dt.timedelta(days=value if epoch1904 or value < 60 else value - 1)
                    value = date.date().isoformat() if date.time() == dt.time(0) else date.isoformat()
                elif value.is_integer():
                    value = int(value)
            cells[index - 1] = value
        if cells and any(v is not None for v in cells.values()):
            rows.append(cells)
        if len(rows) > 10001:
            raise ValueError('Worksheet exceeds 10,000 data rows.')
    if not rows:
        raise ValueError('Worksheet is empty.')
    width = max(max(row) for row in rows) + 1
    columns = [str(rows[0].get(i, '')).strip() if rows[0].get(i) is not None else '' for i in range(width)]
    data = dataset(request.get('name', 'workbook.xlsx') + ' / ' + selected, columns, [[row.get(i) for i in range(width)] for row in rows[1:]])
    data['kind'] = 'xlsx'
    return {'sheets': names, 'data': data, 'warnings': [f'{formula_count} formula cells read from saved cached results; formulas were not recalculated.'] if formula_count else []}


def sqlite_source(request):
    path = pathlib.Path(request['path']).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError('Select an existing SQLite database file.')
    con = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=2)
    try:
        con.execute('PRAGMA query_only=ON')
        deadline = time.monotonic() + 3
        con.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        con.execute('BEGIN')
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT 101")]
        if len(tables) > 100:
            raise ValueError('Database exceeds the 100-table discovery limit.')
        table = request.get('table')
        if table is None:
            return {'tables': tables}
        if table not in tables:
            raise ValueError('Choose an existing table.')
        quote = lambda s: '"' + s.replace('"', '""') + '"'
        info = list(con.execute('PRAGMA table_info(' + quote(table) + ')'))
        columns = [r[1] for r in info]
        numeric = [any(t in r[2].upper() for t in ['INT', 'REAL', 'FLOA', 'DOUB', 'NUM', 'DEC']) for r in info]
        if len(columns) > 50:
            raise ValueError('Table exceeds 50 columns.')
        rows = list(con.execute('SELECT ' + ','.join(map(quote, columns)) + ' FROM ' + quote(table) + ' LIMIT 10001'))
        data = dataset(table, columns, rows, numeric)
        data['kind'] = 'sqlite'
        return {'data': data}
    finally:
        con.close()


def demo(request):
    # Only called by the server for its own temporary demo database.
    con = sqlite3.connect(request['path'])
    try:
        con.execute('CREATE TABLE IF NOT EXISTS sales (date TEXT, region TEXT, revenue REAL, orders INTEGER)')
        con.execute('INSERT INTO sales VALUES (?, ?, ?, ?)', ('2026-10-24', 'Jakarta', 1000, 1))
        con.commit()
        return {'ok': True}
    finally:
        con.close()


if __name__ == '__main__':
    try:
        raw = sys.stdin.buffer.read(7500001)
        if len(raw) > 7500000:
            raise ValueError('Local request exceeds 7.5 MB.')
        request = json.loads(raw)
        action = request.get('action')
        result = workbook(request) if action == 'xlsx' else sqlite_source(request) if action == 'sqlite' else demo(request) if action == 'demo' else (_ for _ in ()).throw(ValueError('Unknown local reader action.'))
        print(json.dumps(result, allow_nan=False))
    except Exception as error:
        print(json.dumps({'error': str(error)}))
        sys.exit(1)
