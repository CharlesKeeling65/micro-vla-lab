"""Render the audited snapshot with updated Markdown and CSS. No network required."""
from pathlib import Path
import html
import json
import re
from urllib.parse import unquote

import mistune

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / 'course'
TAG = '<script type="application/json" id="data">'


def snapshot(page):
    return json.loads(page.split(TAG, 1)[1].split('</script>', 1)[0])


def generate(root, data):
    render = mistune.create_markdown(escape=False, plugins=['table', 'strikethrough'])

    def clean(match):
        url = match[2]
        if url.startswith(('https://', 'http://', '#')):
            return match[0]
        url = url.removeprefix('../')
        if url in ('README.md', 'index.html'):
            url = '#home'
        elif re.fullmatch(r'(?:docs/)?\d{2}-[^/]+\.md', url):
            url = '#read-' + Path(url).name[:2]
        elif url.startswith('index.html#'):
            url = url[len('index.html'):]
        elif not (root / unquote(html.unescape(url.split('#')[0]))).is_file():
            raise FileNotFoundError(url)
        return f'{match[1]}="{url}"'

    for key, entry in data['docs'].items():
        doc = Path(entry['file'])
        if not re.fullmatch(r'docs/[0-9]{2}-[a-z-]+\.md', doc.as_posix()) or doc.name[:2] != key:
            raise ValueError(doc)
        text = render((root / doc).read_text())
        text = re.sub(r'(href|src)="([^"]+)"', clean, text)
        text = text.replace('<table>', '<div class="table-scroll"><table>').replace('</table>', '</table></div>')
        entry['content'] = text.replace('<pre>', '<div class="snippet"><button class="copy" type="button">复制</button><pre>').replace('</pre>', '</pre></div>')
    data['quiz'] = json.loads((root / 'course/questions.json').read_text())
    data['papers'] = json.loads((root / 'references/catalog.json').read_text())
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = (root / 'course/template.html').read_text().replace('@@STYLE@@', (root / 'course/course.css').read_text())
    page = page.replace('@@APP@@', (root / 'course/app.js').read_text()).replace('@@DATA@@', raw)
    if re.search(r'@@[A-Z]+@@', page) or snapshot(page) != data:
        raise ValueError('Unresolved placeholders or embedded data mismatch')
    return page


if __name__ == '__main__':
    path = ROOT / 'index.html'
    page = generate(ROOT, snapshot(path.read_text()))
    temp = path.with_suffix('.html.tmp')
    temp.write_text(page)
    temp.replace(path)
    print('课程页面已重建', len(page.encode()), 'bytes')
