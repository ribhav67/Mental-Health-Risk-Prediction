import shutil
import os

for ds in ['ds1', 'ds2', 'ds3']:
    src = f'outputs/{ds}'
    dst = f'static/images/{ds}'
    if os.path.exists(src):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f'Copied {src} to {dst}')
