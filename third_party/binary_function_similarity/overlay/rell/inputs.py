"""Safe, streaming input inventory. Does not infer source-function identities."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import time

import zstandard
from elftools.elf.elffile import ELFFile


def checked_name(member):
    path = PurePosixPath(member.name)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Unsafe member path: {member.name!r}')
    if not (member.isfile() or member.isdir()):
        raise ValueError(f'Links/special files prohibited: {member.name!r}')
    return str(path)


def archive_inventory(archive, output):
    """Read entire archive once; validate paths/types/duplicates before extraction."""
    start = time.monotonic()
    seen, rows, notes = set(), [], {}
    with open(archive, 'rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                name = checked_name(member)
                if name in seen:
                    raise ValueError(f'Duplicate member: {name}')
                seen.add(name)
                rows.append({'name': name, 'size': member.size, 'file': member.isfile()})
                if member.isfile() and any(x in Path(name).name.lower() for x in ['note', 'readme']):
                    if member.size > 1024 * 1024:
                        raise ValueError(f'Oversize note: {name}')
                    notes[name] = tar.extractfile(member).read().decode('utf8', errors='replace')
    stat = Path(archive).stat()
    result = {'archive': str(Path(archive).resolve()), 'size': stat.st_size,
              'mtime_ns': stat.st_mtime_ns, 'members': rows, 'notes': notes,
              'elapsed_seconds': time.monotonic()-start}
    Path(output).write_text(json.dumps(result, indent=2)+'\n')
    return result


def extract_verified(inventory, destination):
    inv = json.loads(Path(inventory).read_text())
    archive, root = Path(inv['archive']), Path(destination).resolve()
    stat = archive.stat()
    if (stat.st_size, stat.st_mtime_ns) != (inv['size'], inv['mtime_ns']):
        raise ValueError('Archive changed since validation')
    expected = {x['name']: x for x in inv['members']}
    root.mkdir(parents=True, exist_ok=True)
    complete = root / ('.' + archive.name + '.extraction_complete.json')
    if complete.exists():
        previous = json.loads(complete.read_text())
        if previous['inventory_sha256'] != hashlib.sha256(Path(inventory).read_bytes()).hexdigest():
            raise ValueError('Destination belongs to another archive')
        for row in expected.values():
            if row['file'] and (not (root / row['name']).is_file() or (root / row['name']).stat().st_size != row['size']):
                raise ValueError('Completed extraction is incomplete')
        return
    manifest = []
    with archive.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as tar:
            for member in tar:
                name = checked_name(member)
                if name not in expected or member.size != expected[name]['size']:
                    raise ValueError('Archive no longer matches inventory')
                target = root / name
                if not target.resolve().is_relative_to(root):
                    raise ValueError('Destination path escape')
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name+'.partial')
                digest = hashlib.sha256()
                with tar.extractfile(member) as src, tmp.open('wb') as dst:
                    while chunk := src.read(1024*1024):
                        digest.update(chunk)
                        dst.write(chunk)
                if tmp.stat().st_size != member.size:
                    raise ValueError('Truncated member')
                os.replace(tmp, target)
                manifest.append({'path':name, 'size':member.size, 'sha256':digest.hexdigest()})
    complete.write_text(json.dumps({'inventory_sha256':hashlib.sha256(Path(inventory).read_bytes()).hexdigest(), 'files':manifest}, indent=2)+'\n')


def elf_info(path):
    with Path(path).open('rb') as f:
        if f.read(4) != b'\x7fELF':
            return {'format':'non-ELF'}
        f.seek(0)
        elf = ELFFile(f)
        symbols = []
        for section in elf.iter_sections():
            if section['sh_type'] == 'SHT_SYMTAB':
                for sym in section.iter_symbols():
                    if sym['st_info']['type'] == 'STT_FUNC' and sym['st_shndx'] != 'SHN_UNDEF':
                        symbols.append({'name':sym.name, 'value':sym['st_value'], 'size':sym['st_size'], 'section':sym['st_shndx']})
        return {'format':'ELF', 'type':elf['e_type'], 'machine':elf['e_machine'],
                'bits':elf.elfclass, 'little_endian':elf.little_endian, 'functions':symbols}


def main():
    p = argparse.ArgumentParser(__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    inv = sub.add_parser('inventory'); inv.add_argument('archive'); inv.add_argument('output')
    ext = sub.add_parser('extract'); ext.add_argument('inventory'); ext.add_argument('destination')
    info = sub.add_parser('elf'); info.add_argument('path')
    args = p.parse_args()
    if args.command == 'inventory':
        r = archive_inventory(args.archive,args.output)
        print(json.dumps({k:v for k,v in r.items() if k != 'members'},indent=2))
        print(f"members: {len(r['members'])}")
    elif args.command == 'extract':
        extract_verified(args.inventory,args.destination)
    else:
        print(json.dumps(elf_info(args.path),indent=2))


if __name__ == '__main__':
    main()
