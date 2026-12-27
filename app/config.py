from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from pydantic import SecretStr
from urllib.parse import quote


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 数据库
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "ragdb"
    postgres_user: str = "rag"
    postgres_password:  SecretStr

    # 只读数据库
    readonly_user: str = "nw_readonly"
    readonly_password:  SecretStr

    # 模型
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"

    ollama_base_url: str = "http://localhost:11434"
    embed_model: str = "bge-m3"
    embed_dim: int = 1024

    rerank_backend: str = "llm"          # llm / bge / none
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_max_candidates: int = 20      # 最多送入精排的候选条数
    rerank_max_chars: int = 1000         # 单块送审截断长度（避免 512 切掉法条尾部）
    rerank_max_length: int = 1024        # Cross-Encoder tokenizer 最大 token 数

    # 检索
    vector_top_k: int = 30
    keyword_top_k: int = 30
    rrf_k: int = 60
    retrieve_top_k: int = 6
    grade_threshold: float = 0.35

    # 路由（D17：支持规则快车道 + LLM 混合分流及消融实验）
    route_strategy: str = "hybrid"       # hybrid（规则先跑+LLM兜底）/ llm（纯LLM）/ rule（纯规则+启发式兜底）
    route_max_tokens: int = 16           # 路由分类最大输出 token（留余量防 "路由：direct" 被半截切断）

    # 多轮会话记忆与 Checkpointer（D18：滑动窗口控 Token + 启动超时防卡死）
    history_max_turns: int = 6                 # 滑动窗口保留最近 N 轮对话（1 轮 = 1 问 + 1 答）
    history_turn_max_chars: int = 300          # 单条助手回复写入记忆时的截断上限（留住日期与关键数字）
    checkpointer_connect_timeout: float = 5.0  # AsyncPostgresSaver 连接池打开超时（秒）

    # 自反思重试环与防死循环熔断（D19：LLM 反思扩写 + 全局递归步数配置化）
    expand_strategy: str = "hybrid"            # hybrid（第1次重试LLM反思+后续规则兜底）/ llm / rule
    expand_max_tokens: int = 80                # 反思扩写最大输出 token（只需一句简洁检索词）
    max_retry: int = 2                         # 检索低分最大重试次数
    graph_recursion_limit: int = 20            # 图执行步数硬上限：both(8步) + 2次重试(2×4步) = 16步，留 4 步余量

    # 其他
    upload_dir: str = "./data/uploads"

    @property
    def min_safe_recursion_limit(self) -> int:
        """按当前 max_retry 推算全图最长合法路径所需的最小安全递归步数（both 8 步 + 每轮重试 4 步 + 4 步余量）。"""
        return 8 + max(int(self.max_retry), 0) * 4 + 4

    # @property
    # def dsn(self) -> str:
    #     return (
    #         f"postgresql://{self.postgres_user}:{self.postgres_password}"
    #         f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
    #     )
    @property
    def dsn(self) -> str:
        user = quote(self.postgres_user, safe="")
        password = quote(
        self.postgres_password.get_secret_value(),
        safe="",
        )

        return (
            f"postgresql://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    
    # @property
    # def readonly_dsn(self) -> str:
    #     return (
    #         f"postgresql://{self.readonly_user}:{self.readonly_password}"
    #         f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
    #     )
    
    @property
    def readonly_dsn(self) -> str:
        user = quote(self.readonly_user, safe="")
        password = quote(
        self.readonly_password.get_secret_value(),
        safe="",
        )

        return (
        f"postgresql://{user}:{password}"
        f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )



@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
