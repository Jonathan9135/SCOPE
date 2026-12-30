"""Stage user-supplied MNIST test IDX files for fresh CNN or RTL runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path,help="MNIST directory with t10k images and labels, raw or gzip")
    args = cli.parse_args()
    trial = Path(__file__).resolve().parent / "rtl/trial01"
    digests = json.loads((trial/"lock.json").read_bytes())["files"]
    ready = []
    for stem in ("t10k-images-idx3-ubyte","t10k-labels-idx1-ubyte"):
        src = next((q for q in (args.source/stem,args.source/(stem+".gz")) if q.is_file()),None)
        if src is None:
            cli.error("Missing "+stem+" or "+stem+".gz")
        buf = src.read_bytes()
        if buf.startswith(b"\x1f\x8b"):
            buf = gzip.decompress(buf)
        if hashlib.sha256(buf).hexdigest() != digests[stem]:
            cli.error("Unexpected MNIST SHA-256 for "+stem)
        dst = trial/"setup"/(stem+".gz")
        if dst.is_symlink() or (dst.exists() and gzip.decompress(dst.read_bytes()) != buf):
            cli.error("Refusing to replace "+dst.name)
        ready.append((dst,buf))
    for dst,buf in ready:
        if not dst.exists():
            with dst.open("xb") as stream:
                stream.write(gzip.compress(buf,compresslevel=6,mtime=0))
        print("PASS",dst.name,hashlib.sha256(buf).hexdigest())


if __name__=="__main__":
    main()
