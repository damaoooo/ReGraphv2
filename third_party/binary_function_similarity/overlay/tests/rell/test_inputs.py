import io
import json
import tarfile
import pytest
import zstandard
from rell.inputs import checked_name, archive_inventory, extract_verified


@pytest.mark.parametrize('name',['/etc/passwd','../escape','root/../../escape'])
def test_reject_traversal(name):
    with pytest.raises(ValueError): checked_name(tarfile.TarInfo(name))


@pytest.mark.parametrize('kind',[tarfile.SYMTYPE,tarfile.LNKTYPE,tarfile.CHRTYPE,tarfile.FIFOTYPE])
def test_reject_special(kind):
    member=tarfile.TarInfo('safe'); member.type=kind
    with pytest.raises(ValueError): checked_name(member)


def test_archive_inventory_extract_resume(tmp_path):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tar:
        m=tarfile.TarInfo('root/NOTES.txt'); content=b'identity evidence'; m.size=len(content)
        tar.addfile(m,io.BytesIO(content))
    archive=tmp_path/'a.tar.zst'; archive.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))
    inv=tmp_path/'inv.json'; result=archive_inventory(archive,inv)
    assert result['notes']=={'root/NOTES.txt':'identity evidence'}
    dest=tmp_path/'out'; extract_verified(inv,dest); extract_verified(inv,dest)
    assert (dest/'root/NOTES.txt').read_bytes()==content
    (dest/'root/NOTES.txt').write_bytes(b'bad')
    with pytest.raises(ValueError): extract_verified(inv,dest)


def test_duplicate_member_rejected(tmp_path):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tar:
        for _ in range(2): tar.addfile(tarfile.TarInfo('duplicate'))
    archive=tmp_path/'a.tar.zst'; archive.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))
    with pytest.raises(ValueError): archive_inventory(archive,tmp_path/'inv.json')
