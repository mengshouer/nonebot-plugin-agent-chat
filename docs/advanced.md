# 高级用法

首次安装见 [README](../README.md)。插件自己的配置文件和 CLI 相对路径默认以 **Bot 工作目录**为基准；Profile、Prompt、数据库和图片缓存等插件数据目录由 `nonebot-plugin-localstore` 管理（见下文）。

## 配置与重载

平台标识区分大小写，例如 `QQClient`、`Telegram`，不是适配器包名。`nonebot-agent-chat --platform-list` 可在未配置 Bot 时查询，附加 `--json` 输出结构化列表；这不是已连接平台的清单。白名单、平台覆盖和 Profile 规则使用同一套平台标识。NoneBot `SUPERUSERS` 的适配器前缀是另一套规则，与这里的平台标识不同。

默认配置文件是 `.env.agent_chat`。Profile、Prompt、数据库和图片缓存统一存放在 `nonebot-plugin-localstore` 的插件数据目录下（Linux 通常为 `~/.local/share/nonebot2/nonebot_plugin_agent_chat/`，其中的 `profiles/` 存放 Profile、`prompts/` 存放提示词）。插件本身不提供目录设置项，要改位置请在 Bot 的全局 `.env` / `.env.prod` 中配置 localstore（`LOCALSTORE_USE_CWD` / `LOCALSTORE_DATA_DIR` / `LOCALSTORE_PLUGIN_DATA_DIR`）。启动前可用 `AGENT_CHAT_ENV_FILE` 指定其他配置文件。

```bash
nonebot-agent-chat --config-list
nonebot-agent-chat --config-explain AGENT_CHAT_IMAGE_REPLY_MODE
nonebot-agent-chat --config-set AGENT_CHAT_MAX_SEARCHES=5
nonebot-agent-chat --config-unset AGENT_CHAT_MAX_SEARCHES
nonebot-agent-chat --reload
```

清单显示当前值、来源和是否需重启。常用示例见 [`.env.agent_chat.example`](../.env.agent_chat.example)，安装包中对应 `nonebot_plugin_agent_chat/env.agent_chat.example`。配置和 Profile 命令支持 `--json` 输出。

手改文件后执行 `/agentctl reload` 或 `nonebot-agent-chat --reload`。CLI 编辑会写重载标记，Bot 在下一条消息路由前处理，并发消息等待已开始的重载完成。配置不自动轮询；解析或校验失败保留旧配置，并在 status 中记录错误。

`AGENT_CHAT_PRIORITY` 需要重启；`AGENT_CHAT_ENV_FILE` 同样在启动时固定。其余以配置查询和重载结果为准。群中显示摘要，私聊可查看差异。

## Profile 与 Prompt

| 字段 | 用途 |
|---|---|
| `protocol` / `model` | 必填，协议与服务商模型 ID |
| `api_key_env` / `base_url` | 凭据环境变量名；可选兼容网关地址 |
| `capabilities` | `vision` / `tools` / `reasoning` 开关 |
| `reasoning_effort` | `provider_default` / `off` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` |
| `search_mode` | `off` / `builtin_web_search` / `exa` |
| `responses_store` | Responses 响应存储开关，默认 `false` |
| `responses_compatibility_mode` | 兼容只支持核心 Responses 字段的网关；省略可选工具控制、来源 `include` 和 reasoning summary；搜索调用次数仍由本地检查，但不再由服务端 `max_tool_calls` 限制 |
| `system_prompt` / `system_prompt_file` | 内联提示词或 Prompt 目录中的 Markdown 文件 |
| `context_window` | 模型最大上下文窗口（token 数，默认 `200000`；仅用于插件计算压缩时机，不改变服务商真实限制） |
| `fallback_profiles` | 非递归的候选 Profile ID 列表 |
| `enabled_tools` | 显式启用的自定义只读工具 |

示例见 [`profiles.example`](../src/nonebot_plugin_agent_chat/profiles.example)。支持 `openai-completions`、`openai-responses`、`anthropic-messages`，搜索可用协议内建搜索或 Exa。具体模型的能力与参数支持需向服务商确认。

已有环境变量优先于 dotenv。Profile 内联的非空 `api_key` / `exa_api_key` 是例外，优先于对应 `*_env`，但会明文写在文件中。`null`、空串、纯空白回落环境变量；非空凭据的首尾空白或控制字符会被拒绝。推荐环境变量引用，不要通过命令行参数传密钥。

Prompt 优先级：非空 `system_prompt` → `system_prompt_file` → 全局默认文件（`AGENT_CHAT_DEFAULT_SYSTEM_PROMPT_FILE`，默认 `default.md`）→ 内置中立提示词。

文件使用 UTF-8 Markdown，不支持模板。全局文件不存在时使用内置提示词，存在但为空表示不使用提示词；显式引用文件缺失或编码错误会导致重载失败。路径必须在 Prompt 目录内，不能通过绝对路径或 `..` 越界。修改后重载生效，运行中的请求保留原快照。

`/agentctl use <profile>` 临时全局覆盖，重启恢复默认配置。Room 绑定独立持久化，不跟随全局切换。Room 提问从当前绑定 profile 开始，按它的 `fallback_profiles` 尝试备用 profile；切换只对当前请求生效，不改写 Room 绑定。模型返回 HTTP 错误时，只要尚未生成可见正文且未执行本地工具，也会尝试 fallback（包括不会重试的 HTTP 4xx）；这只决定是否换 profile，原 profile 是否重试仍按错误的 `retriable` 属性判断。已有可见正文或本地工具执行后不切换。

## 超时与部分回答

- `AGENT_CHAT_RUN_TIMEOUT_SECONDS` 默认 `0`：不因总耗时长而中断正在推进的任务。显式设为正数可开启安全总时长上限；等待全局并发槽和 Room 管理锁共用一份排队预算，拿到锁后重新获得完整执行预算。并发满额和 Room 忙时仍按原规则直接拒绝新请求，不新增无界队列。队列超时记为 `run_queue_timeout`，执行超时记为 `run_timeout`。
- Profile 的 `request_timeout_seconds` 默认 `300` 秒，同时限制网络读写等待和单次模型请求的**无实际进展时间**。正文、reasoning delta、工具参数和新的搜索阶段会刷新计时；空 SSE 心跳和重复状态不会。思考内容不展示，仅在兼容工具续轮时按 provider 的原始字段回传。完全静默的深度思考也受此限制，可按 Profile 显式调高，不按 effort 隐式放大。
- 轮数、工具调用、搜索次数和输出 token 预算仍生效；本地工具继续使用 `AGENT_CHAT_TOOL_TIMEOUT_SECONDS`。自定义 hook/工具代码仍是可信扩展，应自行保证可取消且不阻塞 event loop。
- 模型请求超时或执行硬上限触发时，若已有可展示正文，会交付已完成轮次及当前 stream 的已生成正文，并追加 `[回答因执行超时未完成]`，不再重试或切换 fallback，也不会执行未完成的工具调用。`RunResult.partial=True`，元数据记录 `completed` 与 `run_timeout_partial`；尚未收到的 token 用量不估填。
- Room 保存本次提问和带标记的部分回答，便于追问；超时后的回答不再触发额外压缩请求。若正文已完成，之后可选的自动压缩触及硬上限不会丢弃该回答。手动取消及 shutdown 不转成部分成功；无正文的超时仍报错、不写入空 assistant 消息。
- 升级时请检查显式配置：旧 `.env.agent_chat` 中的 `AGENT_CHAT_RUN_TIMEOUT_SECONDS=180` 和 Profile 中的 `request_timeout_seconds=120` 仍会覆盖新默认值，不会自动迁移。
- 超时属于可重试的瞬时错误：无正文的空闲超时会按现有策略重试一次，并按 fallback 链依次尝试。代价是最坏情况下用户要等到 `2 × 失败候选 profile 数 × request_timeout_seconds`（默认上限约 30 分钟）才看到错误；如果希望快速失败，请把对应 profile 的 `request_timeout_seconds` 调低，或减少 fallback 链。

## Profile 规则

管理员可以给平台或群绑定默认 Profile：

```text
/agentctl rule set qq-safe
/agentctl rule set qq-safe platform
/agentctl rule list
/agentctl rule unset
/agentctl rule unset platform
```

第一条绑定当前群，第二条绑定当前平台。指定其他群用 `group <id>`，跨平台 ID 写为 `<平台标识>:<群ID>`；私聊必须明确目标。

```bash
nonebot-agent-chat --rule-set qq-safe --scope QQClient --group 123456789
nonebot-agent-chat --rule-set qq-safe --scope QQClient
nonebot-agent-chat --rule-list --json
nonebot-agent-chat --rule-unset --scope QQClient --group 123456789
```

优先级：**Room > `/agentctl use` 临时覆盖 > 群规则 > 平台规则 > 默认 Profile**。`use` 切回配置的默认 Profile 可解除临时覆盖。规则存入 SQLite，下一次提问生效；私聊不参与，也没有 topic 级规则。被引用的 Profile 删除后会报错，不会静默换模型。群中只显示本会话规则，完整规则在私聊或 CLI 查看。

## Agent Room

设置 `AGENT_CHAT_ROOM_ENABLED=true` 并重载。管理命令仅 superuser；已放行会话中的用户（私聊匹配 `AGENT_CHAT_ALLOWED_USERS`，群聊匹配 `AGENT_CHAT_ALLOWED_GROUPS`）可用 `ask` 与只读的 `status`：

```text
/agent_room new [name]       # superuser
/agent_room use <profile>    # superuser
/agent_room compact [focus]  # superuser
/agent_room clear            # superuser
/agent_room close            # superuser
/agent_room list             # superuser，列出本会话的 Room
/agent_room delete <ID前缀>  # superuser，立即删除并清理图片
/agent_room status           # superuser 或已放行用户
/agent_room ask <question>   # superuser 或已放行用户
/agent_room <question>       # 同上，`ask` 可省略
/ar ...                      # 与 /agent_room 完全等价
```

`list` 按新→旧列出本会话的 Room（含已关闭与升级前的 legacy Room），并给出 8 位 ID 前缀；`delete` 按唯一前缀立即删除该 Room、它的消息和缓存图片，**不可恢复**。删除只限本会话的 Room，不能跨群操作。`clear` 只清空当前活跃 Room 的历史；`close` 只停用，磁盘占用要等保留期清理。

短别名 `/ar` 与 `/agent_room` 共用同一套子命令和权限，例如 `/ar 你好`、`/ar ask 你好`、`/ar status`。首个词精确等于子命令名时才当作子命令，否则整段都是问题；**不做拼写纠错**，`/ar statsu` 会作为问题调用模型。

未放行用户发裸命令或纯文本时会被静默忽略（与 `/llm` 未放行时的行为一致）；只有显式子命令（如 `/ar ask 你好`、`/ar new`）才会收到无权限提示。

### Room 自动提问

设置 `AGENT_CHAT_ROOM_AUTO_ASK=true` 后，本该触发 bot 的消息（`AGENT_CHAT_TRIGGERS`、`AGENT_CHAT_ENABLE_AT` 的 @bot、私聊自动回复）在该会话**已有活跃 Room** 时会改走 Room 的有记忆路径，群里就不用每条都打命令。

- 白名单、@ 门槛和冷却仍按原规则生效，不会对无关闲聊回复。
- 没有活跃 Room 时静默回退为无记忆回答（只记 debug 日志）；Room 忙时仍直接拒绝，不降级、不排队。
- 私聊与群聊共用同一开关；建议先用 `/agent_room new` 建好 Room 再打开。
- Room 绑定的 Profile 必须具备视觉能力（`capabilities.vision`），否则带图提问会明确报错，而不是退回无记忆路径。

Room 的提问与回答存入数据库，图片使用本地缓存。当累计上下文达到当前 Profile `context_window`（默认 `200000` tokens）的 `AGENT_CHAT_ROOM_COMPACT_THRESHOLD_PERCENT`（默认 `80%`）或遇到上下文超限报错时，插件会自动将早期问答滚动压缩为结构化摘要并保留近期原文；也可随时执行 `/agent_room compact [关注点]`（CLI 会话内 `:compact [关注点]`）主动压缩。已被归纳进摘要的早期轮次仅保留文字摘要并清理原图缓存，近期未压缩轮次的图片正常保留。`clear` 清除该 Room 历史与摘要，`close` 关闭 Room，不等同于删除全部历史数据。不需要持久化请保持默认关闭。

**同一 Room 忙时，新提问会被拒绝，不会后台排队。** 请求受并发、超时和 `/agentctl cancel` 管理。Room 按会话隔离，Telegram 论坛 topic 另行隔离；同一群/话题的 Room 由全体成员共用（不是每位提问者独享的私人会话），私聊则为每人独立一份——放行用户都能提问，也都能看到 Room 上下文里引用到的内容。这意味着任一放行成员都可以让模型复述上下文中的他人内容：只把可信成员加入白名单。

升级注意：Room 的会话键在群/话题中不再包含提问者，旧版本创建的**群** Room 不会被自动迁移，也不会被保留期清理。它们在 `/ar list` 中显示为 `[legacy]`，可用 `/ar delete <ID 前缀>` 删除；想保留历史则需手动迁移或重新 `/agent_room new`。私聊 Room 不受影响。

## 图片与长回答

默认按 `AGENT_CHAT_MESSAGE_CHUNK_CHARS=1000` 分条，间隔由 `AGENT_CHAT_MESSAGE_SEND_DELAY_SECONDS` 控制。Telegram 默认平台覆盖为 `0`，使用平台的 4096 UTF-16 code units 上限。

`AGENT_CHAT_MESSAGE_CHUNK_CHARS_BY_PLATFORM` 可覆盖平台设置。未知平台设为 `0` 时先尝试整段发送，拒绝后自适应拆分。重试仍失败时会提示部分或全部内容发送失败。

图片回复安装见 [README](../README.md#图片回复)。`off` 仅文字，`auto` 按长度/表格/代码块转图，`always` 优先转图。常用参数：

- `AGENT_CHAT_IMAGE_REPLY_MIN_CHARS`：默认 1000。
- `AGENT_CHAT_IMAGE_REPLY_MAX_HEIGHT`：默认 8000。
- `AGENT_CHAT_IMAGE_REPLY_TIMEOUT_SECONDS`：默认 20。

覆盖优先级：**平台 > Profile > 全局**。Telegram 默认 `AGENT_CHAT_IMAGE_REPLY_MODE_BY_PLATFORM={"Telegram":"off"}`，想启用可改为 `{"Telegram":"auto"}`。Chromium 按需启动，投递结束后释放；渲染不可用时退回文字。

来源页脚由 `AGENT_CHAT_SHOW_SOURCES_TEXT` / `AGENT_CHAT_SHOW_SOURCES_IMAGE` 控制，也支持 `_BY_PLATFORM` 和 Profile 覆盖。图片来源关闭时隐藏整个图片页脚，包括正文链接的原始 URL；文字正文的链接不受这些页脚开关影响。

本地检查排版，不调用模型或发送消息：

```bash
nonebot-agent-chat --render-image out.png --render-input answer.md
```

远程 URL 图片有公共 IP 校验和流式字节限制；平台媒体由 adapter 下载后检查大小，并非所有路径都有下载中的内存硬上限。渲染禁用 JS 并阻止资源加载，但不是执行不可信代码的沙箱。

## CLI 与交互编辑器

CLI 不启动 Bot，但会按 Bot 的 NoneBot 配置解析 localstore 目录，因此默认与 Bot 读写同一份数据。`--data-dir` / `--profiles-dir` 可显式指定（调试数据默认写到 `<数据目录>/debug/`）。不带问题进入交互会话：

```bash
nonebot-agent-chat
nonebot-agent-chat --profile openai-chat --image ./image.png "描述图片"
nonebot-agent-chat --profile-new qq-safe --from openai-chat
nonebot-agent-chat --profile-set qq-safe model=replace-with-your-model
nonebot-agent-chat --profile-remove qq-safe
```

会话内可用 `:config`、`:profile`、`:reload`、`:help`、`:quit`，例如 `:config set AGENT_CHAT_MAX_SEARCHES=5`。编辑参数可重复，整批校验通过后写入；单文件原子替换。删除 Profile 前会提示规则和 Room 引用，仍需自行处理引用。

安装 `[tui]` extra 后，用 `--config-edit` / `--profile-edit [name]`，或会话内 `:config edit` / `:profile edit`。

| 按键 | 用途 |
|---|---|
| `Ctrl+←` / `Ctrl+→` | 切换设置 / Profiles 标签 |
| `Tab` / `Shift+Tab` | 切换焦点 |
| `↑` / `↓`、`PageUp` / `PageDown` | 浏览列表 |
| `/` | 过滤项目 |
| `Enter` | 编辑或确认 |
| `n` | 新建 Profile |
| `Ctrl+D` | 删除，Profile 需确认 |
| `Ctrl+S` / `s` | 保存并请求重载 |
| `Ctrl+Z` / `u` | 放弃未保存改动 |
| `Ctrl+Q` / `Ctrl+C` | 退出，未保存时确认 |

字母快捷键仅在非文本输入时生效。终端可能截获 `Ctrl+S`，可用 `s`；弹窗可点保存或使用终端支持的 `Ctrl+Enter`。改动先暂存，保存才落盘；本地会话立即重载，Bot 在下一条消息前重载。

已存储凭据不以原值预填。直接凭据字段的占位符原样保存表示保留，清空表示回落环境变量；扩展请求字段默认隐藏，不应用编辑器查看密钥。

按群规则试跑：

```bash
nonebot-agent-chat --scope QQClient --group 123456789 "你好"
```

这会真实调用模型，读取 Bot 的生产数据目录并写入运行历史，不是离线预览。可用 `--data-dir` 指定其他目录。

## 开发与扩展

开发步骤见[贡献指引](../CONTRIBUTING.md)。扩展插件先 require 再 import：

```python
from nonebot import require

require("nonebot_plugin_agent_chat")

from nonebot_plugin_agent_chat import (
    RunContext,
    ToolContext,
    ToolOutput,
    ToolRisk,
    ToolSpec,
    register_after_response,
    register_before_run,
    register_before_tool,
    register_tool,
)
```

工具受当前 Profile allowlist 和 `ToolRisk.READ_ONLY` 检查，但扩展仍是可信 Python 代码，没有进程隔离。不要加载来源不明的扩展。

`AgentChatService`、adapters、storage 属于内部实现，0.x 不承诺兼容。平台标识直接使用 UniSeg 的 `SupportScope.value`；只有需要特殊投递行为时才在 `platforms.py` 增加策略，不必为每个平台新增条目。新平台仍需验证实际消息、权限与投递。
