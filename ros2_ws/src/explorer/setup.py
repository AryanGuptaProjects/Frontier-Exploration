import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'explorer'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Aryan Gupta',
    maintainer_email='aryangupta15096@gmail.com',
    description='Frontier-based autonomous exploration node for SLAM + Nav2.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'explorer = explorer.explorer_node:main',
        ],
    },
)
