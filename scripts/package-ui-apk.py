"""Package a JS-only beta update using the unchanged 0.4.1 native runtime.

Requires a production export:embed bundle compiled with the installed Hermes
compiler. Output is unsigned; zipalign and apksigner must run afterwards.
Rejects changed image resources; native/dependency changes require Gradle.
"""
import json
import struct
import zipfile
import hashlib
import io
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EMBED = Path(sys.argv[1])
BASE = ROOT / 'artifacts/vazam-0.4.1-beta-arm64.apk'
OUTPUT = Path(sys.argv[2])
CONFIG = json.loads((ROOT / 'app/app.json').read_text())['expo']
VERSION = CONFIG['version']
BUILD = CONFIG['android']['versionCode']
assert len(VERSION) == len('0.4.1'), 'Manifest replacement requires equal-length version strings'
assert BUILD > 5


def manifest_version(raw):
    data = bytearray(raw)
    strings = []
    offset = 8
    changed = 0
    while offset < len(data):
        kind, header, size = struct.unpack_from('<HHI', data, offset)
        assert size >= header and offset + size <= len(data)
        if kind == 1:
            count, _, flags, start = struct.unpack_from('<IIII', data, offset + 8)
            assert not flags & 0x100, 'Expected UTF-16 Android manifest string pool'
            for index in range(count):
                relative = struct.unpack_from('<I', data, offset + header + index * 4)[0]
                position = offset + start + relative
                length = struct.unpack_from('<H', data, position)[0]
                assert length < 0x8000
                position += 2
                value = data[position:position + length * 2].decode('utf-16le')
                strings.append(value)
                if value == '0.4.1':
                    data[position:position + length * 2] = VERSION.encode('utf-16le')
                    changed += 1
        elif kind == 0x102:
            extension = offset + 16
            name = struct.unpack_from('<I', data, extension + 4)[0]
            if strings[name] == 'manifest':
                start, stride, count = struct.unpack_from('<HHH', data, extension + 8)
                for index in range(count):
                    attribute = extension + start + index * stride
                    name = struct.unpack_from('<I', data, attribute + 4)[0]
                    if strings[name] == 'versionCode':
                        assert data[attribute + 15] == 0x10
                        assert struct.unpack_from('<I', data, attribute + 16)[0] == 5
                        struct.pack_into('<I', data, attribute + 16, BUILD)
                        changed += 1
        offset += size
    assert changed == 2, f'Expected exactly two version changes, got {changed}'
    return bytes(data)


with zipfile.ZipFile(BASE) as source:
    # Compiled Android resources are already in the base APK. Refuse to package
    # any changed/missing assets because resources.arsc would also need rebuilding.
    resources = list((EMBED / 'res').rglob('*.png'))
    assert resources, 'No exported assets found'
    def pixels(raw):
        image = Image.open(io.BytesIO(raw)).convert('RGBA')
        return image.size, hashlib.sha256(image.tobytes()).hexdigest()
    native_images = {pixels(source.read(name)) for name in source.namelist() if name.startswith('res/') and name.endswith('.png')}
    resource_table = Path('/tmp/vazam-base-resources.txt').read_text()
    for path in resources:
        assert 'drawable/' + path.stem + ':' in resource_table, f'Missing resource name: {path.stem}'
        assert pixels(path.read_bytes()) in native_images, f'Native asset changed: {path}'
    bundle = (EMBED / 'index.android.hbc').read_bytes()
    assert bundle[:8] == source.read('assets/index.android.bundle')[:8], 'Hermes format mismatch'
    config = json.loads(source.read('assets/app.config'))
    assert config['version'] == '0.4.1' and config['android']['versionCode'] == 5
    config['version'] = VERSION
    config['android']['versionCode'] = BUILD
    replacements = {
        'AndroidManifest.xml': manifest_version(source.read('AndroidManifest.xml')),
        'assets/index.android.bundle': bundle,
        'assets/app.config': json.dumps(config).encode(),
    }
    with zipfile.ZipFile(OUTPUT, 'w') as target:
        for entry in source.infolist():
            if entry.filename.startswith('META-INF/') and entry.filename.upper().endswith(('.SF', '.RSA', '.DSA', '.EC', 'MANIFEST.MF')):
                continue
            target.writestr(entry, replacements.get(entry.filename, source.read(entry.filename)))
print(f'{OUTPUT}: updated bundle/config/manifest; {len(resources)} native assets verified unchanged')
