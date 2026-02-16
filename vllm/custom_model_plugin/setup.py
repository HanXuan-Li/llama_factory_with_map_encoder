from setuptools import setup

setup(
    name="CustomQwen2_5_VL",
    version="0.1",
    packages=["CustomQwen2_5_VL"],
    entry_points={
        "vllm.general_plugins": [
            "register_my_model = CustomQwen2_5_VL:register",
        ]
    }
)