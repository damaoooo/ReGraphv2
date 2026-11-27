"""Exact ELF file-offset -> IDA address identity audit (no fuzzy names)."""
from collections import Counter, defaultdict
from pathlib import Path
import json


def map_elf_identities(binary, identity_path=None, variant=None):
    import ida_funcs
    import ida_idaapi
    import ida_loader
    import ida_name
    from elftools.elf.elffile import ELFFile

    binary = Path(binary)
    with binary.open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            return {'status': 'not_elf', 'records': [], 'accepted': {}}
        stream.seek(0)
        elf = ELFFile(stream)
        table = elf.get_section_by_name('.symtab')
        if table is None:
            return {'status': 'missing_symtab', 'records': [], 'accepted': {}}
        allowed = None
        if identity_path:
            audit = json.loads(Path(identity_path).read_text())
            allowed = set(audit['mappings'][variant]['exact_unique_names'])
        records = []
        for sym in table.iter_symbols():
            if sym['st_info']['type'] != 'STT_FUNC' or not isinstance(sym['st_shndx'], int):
                continue
            section = elf.get_section(sym['st_shndx'])
            offset = sym['st_value'] if elf['e_type'] == 'ET_REL' else sym['st_value'] - section['sh_addr']
            row = {'name': sym.name, 'section_index': sym['st_shndx'], 'section': section.name,
                   'section_offset': offset, 'size': sym['st_size'], 'status': 'unmapped'}
            records.append(row)
            if section['sh_type'] == 'SHT_NOBITS' or not (section['sh_flags'] & 4):
                row['status'] = 'non_code_section'
                continue
            if offset < 0 or offset >= section['sh_size']:
                row['status'] = 'outside_section'
                continue
            file_offset = section['sh_offset'] + offset
            row['file_offset'] = file_offset
            ea = ida_loader.get_fileregion_ea(file_offset)
            if ea == ida_idaapi.BADADDR:
                row['status'] = 'unmapped_file_offset'
                continue
            if ida_loader.get_fileregion_offset(ea) != file_offset:
                row['status'] = 'noninvertible_file_mapping'
                continue
            row['fva'] = hex(ea)
            row['ida_name'] = ida_name.get_name(ea)
            func = ida_funcs.get_func(ea)
            if func is None or func.start_ea != ea:
                row['status'] = 'not_ida_function_start'
                continue
            row['status'] = 'address_verified'
            if allowed is not None and sym.name not in allowed:
                row['status'] = 'not_unique_original_name'
        names = Counter(row['name'] for row in records)
        at_address = defaultdict(list)
        for row in records:
            if 'fva' in row:
                at_address[row['fva']].append(row)
        for row in records:
            if row['status'] == 'address_verified':
                if names[row['name']] != 1:
                    row['status'] = 'duplicate_elf_name'
                elif len(at_address[row['fva']]) != 1:
                    row['status'] = 'multiple_symbols_at_address'
                elif allowed is not None:
                    row['status'] = 'accepted'
        return {'status': 'audited', 'elf_type': elf['e_type'], 'elf_machine': elf['e_machine'],
                'bitness': elf.elfclass, 'identity_path': identity_path, 'variant': variant,
                'counts': dict(Counter(row['status'] for row in records)),
                'records': records,
                'accepted': {row['fva']: row['name'] for row in records if row['status'] == 'accepted'}}
