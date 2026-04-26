"""
全局系统配置。

从环境变量（或 .env 文件）读取所有可配置项，统一通过 `settings` 单例访问。
"""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """SegLoop 全局配置，通过 pydantic-settings 自动读取环境变量"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- LLM 配置 ----
    anthropic_api_key: str = Field(default="", description="Anthropic API Key")
    openai_api_key: str = Field(default="", description="OpenAI API Key（备用）")
    llm_provider: str = Field(default="anthropic", description="anthropic | openai")
    llm_model: str = Field(default="claude-sonnet-4-5", description="使用的模型名称")

    # ---- 路径配置 ----
    experiments_dir: Path = Field(default=Path("experiments"))
    state_pool_path: Path = Field(default=Path("experiments/state_pool.json"))
    experience_db_path: Path = Field(default=Path("experiments/experience_db"))

    # ---- mmsegmentation 配置 ----
    mmseg_base_dir: Path = Field(default=Path("/opt/mmsegmentation"))
    train_backend: str = Field(default="docker", description="docker | conda | direct")
    docker_image: str = Field(default="mmseg:latest")
    conda_env_name: str = Field(default="mmseg")
    # 自定义训练命令模板（空则使用默认）
    train_cmd_template: str = Field(default="")

    # ---- 迭代控制 ----
    max_rounds: int = Field(default=10, ge=1)
    debug_max_retry: int = Field(default=3, ge=1)
    train_poll_interval: int = Field(default=60, ge=10, description="训练轮询间隔（秒）")
    oom_batch_reduce_max: int = Field(default=2, ge=0, description="OOM 时最多降 batch 次数")

    # ---- 学术检索 ----
    pwc_api_base: str = Field(default="https://paperswithcode.com/api/v1")
    semantic_scholar_api_base: str = Field(
        default="https://api.semanticscholar.org/graph/v1"
    )
    arxiv_api_base: str = Field(default="http://export.arxiv.org/api")

    def ensure_dirs(self) -> None:
        """确保必要目录存在"""
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.experience_db_path.mkdir(parents=True, exist_ok=True)

    def get_version_dir(self, version: str) -> Path:
        """获取指定版本的目录路径"""
        return self.experiments_dir / version

    def get_train_command(self, version: str, config_relative_path: str) -> list[str]:
        """
        根据 train_backend 构建训练启动命令。

        Args:
            version: 版本号，如 v1.0
            config_relative_path: 相对于 experiments_dir 的 config 路径

        Returns:
            命令列表，可直接传给 subprocess.Popen
        """
        work_dir_abs = self.experiments_dir.resolve()
        config_abs = (work_dir_abs / config_relative_path).as_posix()
        version_work_dir = (work_dir_abs / version).as_posix()

        if self.train_cmd_template:
            # 用户自定义命令模板
            cmd_str = self.train_cmd_template.format(
                config_path=config_abs,
                work_dir=version_work_dir,
                version=version,
            )
            return cmd_str.split()

        if self.train_backend == "docker":
            return [
                "docker", "run", "--gpus", "all", "--rm",
                "-v", f"{work_dir_abs.as_posix()}:/experiments",
                "-v", f"{self.mmseg_base_dir.as_posix()}:/mmseg",
                self.docker_image,
                "python", "/mmseg/tools/train.py",
                f"/experiments/{config_relative_path}",
                "--work-dir", f"/experiments/{version}",
            ]

        if self.train_backend == "conda":
            return [
                "conda", "run", "-n", self.conda_env_name,
                "python", str(self.mmseg_base_dir / "tools" / "train.py"),
                config_abs,
                "--work-dir", version_work_dir,
            ]

        # direct: mmseg 已安装在当前环境
        return [
            "python", str(self.mmseg_base_dir / "tools" / "train.py"),
            config_abs,
            "--work-dir", version_work_dir,
        ]


# 全局单例，整个系统统一从此读取配置
settings = Settings()
