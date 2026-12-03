from setuptools import setup

setup(
    name="gaaif_ros",
    version="1.0.0",
    packages=["gaaif_ros"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/gaaif_ros"]),
                ("share/gaaif_ros", ["package.xml"]), ("share/gaaif_ros/launch", ["launch/sil.launch.py"])],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 software-in-the-loop test of GA-AIF",
    license="MIT",
    entry_points={"console_scripts": ["sim = gaaif_ros.sim_node:main", "assessor = gaaif_ros.assessor_node:main",
                                      "recorder = gaaif_ros.recorder_node:main"]},
)
