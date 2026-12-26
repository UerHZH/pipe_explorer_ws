from glob import glob
from setuptools import setup

name = 'pipe_explorer'
setup(
    name=name, version='0.1.0', packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        *[(f'share/{name}/{d}', glob(f'{d}/*')) for d in ('urdf', 'launch', 'config', 'networks')],
    ],
    install_requires=['setuptools'], zip_safe=True,
    entry_points={'console_scripts': [
        'explorer = pipe_explorer.explorer:main',
        'monitor = pipe_explorer.monitor:main',
        'mapper = pipe_explorer.mapper:main',
        'junction_experiment = pipe_explorer.experiment:main',
        'record = pipe_explorer.record:main',
        'generate_pipe = pipe_explorer.pipe_model:main',
    ]},
)
