"""Download and verify the Wikipedia corpus and prebuilt Search-R1 FlatIP index."""
import gzip
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path('retrieval_assets')
PARTS = {
    'part_aa': 'a8a6a246951da4bbc8771a223283ef61963882a32864d9044ec00abb90fc3023',
    'part_ab': 'b6d9bc943626fe7cb44de4c849e9379e7f272ab216c0552acbcf2390cc033c11',
}


def copy_verified(source, destination, expected):
    digest = hashlib.sha256()
    while block := source.read(8 * 1024 * 1024):
        digest.update(block)
        destination.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {source.name}')


def download():
    ROOT.mkdir(exist_ok=True)
    snapshot_download('intfloat/e5-base-v2', revision='f52bf8ec8c7124536f0efb74aca902b2995e5bcd',
                      local_dir=ROOT / 'e5-base-v2', allow_patterns=[
                          'config.json', 'model.safetensors', 'tokenizer.json',
                          'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt'])
    corpus = ROOT / 'wiki-18.jsonl'
    if not corpus.exists():
        archive = hf_hub_download('PeterJinGo/wiki-18-corpus', 'wiki-18.jsonl.gz', repo_type='dataset',
                                  revision='69c1c00ffe7c5554c68d8548355cb22e46aabc51',
                                  local_dir=ROOT / 'downloads')
        tmp = corpus.with_suffix('.tmp')
        with gzip.open(archive, 'rb') as source, tmp.open('wb') as dest:
            copy_verified(source, dest, '43d7d3f58d01d711d95b00b70584211eea639fa46802905a4b7e11cf0617752d')
        tmp.replace(corpus)
    index = ROOT / 'e5_Flat.index'
    if not index.exists():
        tmp = index.with_suffix('.tmp')
        with tmp.open('wb') as dest:
            for name, digest in PARTS.items():
                path = hf_hub_download('PeterJinGo/wiki-18-e5-index', name, repo_type='dataset',
                                       revision='a4d31160a035f30764604f4827cd8f1d0315eb86',
                                       local_dir=ROOT / 'downloads')
                with open(path, 'rb') as source:
                    copy_verified(source, dest, digest)
        tmp.replace(index)


if __name__ == '__main__':
    download()
