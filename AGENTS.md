# AGENTS.md

本文件定义本工作区及通用开发任务中所有编码 Agent 必须遵守的工具链规范。

---

## 1. Shell 环境：使用 Brush (`brush`)

- 默认使用 **Brush**（`brush`，Rust 实现的 Bash 兼容 shell）执行命令行任务与脚本，替代传统的 `bash` / `sh` 或其它临时 shell 包装。
- 在非交互式命令执行时，优先通过 `brush -c "<command>"` 运行 Bash 风格命令与管道，保持命令写法简洁、跨平台一致。
- 仅在明确要求使用特定宿主 shell（如 Windows 原生管理命令必须调用 `pwsh`）时才例外。

---

## 2. Git Worktree：使用 Worktrunk 替代原生 `git worktree`

- 创建、切换、查看、合并或清理 Git worktree 时，统一使用 **Worktrunk**，不要直接使用原生 `git worktree add` / `git worktree remove`。
- **命令调用约定**：
  - 在未启用 `wt` shell 别名或 Windows 环境下（`wt.exe` 易与 Windows Terminal 冲突），统一使用 **`git wt`**（或 `git-wt`）；若环境已确认 `wt` 指向 Worktrunk，也可使用 `wt`。
- **常用操作**：
  - 查看所有 worktree 及状态：`git wt list`
  - 切换到已有分支/worktree：`git wt switch <branch>`
  - 基于当前或指定基线新建分支与 worktree：`git wt switch -c <branch>`（可加 `--base <base-branch>`）
  - 本地合并当前分支并清理 worktree：`git wt merge`
  - 删除不再需要的 worktree 与分支：`git wt remove [branch]`（强删未合并分支用 `-D`，保留分支仅删目录用 `--no-delete-branch`）
- 需要查看具体参数时，运行 `git wt --help` 或 `git wt <subcommand> --help`。

---

## 3. Cargo / Rust：统一通过 `cargo gc` 运行

- 日常开发和验证默认使用 **Debug** 构建。
- 每次编译 **Release** 版本前，必须先获得用户明确许可；不得将普通开发、测试或性能优化请求视为默认许可。
- 所有 Cargo 命令必须通过 `cargo gc` 执行，以在构建后自动清理过期构建产物、避免 `target/` 持续膨胀：
  - `cargo gc build`
  - `cargo gc check`
  - `cargo gc test`
  - `cargo gc clippy --all-targets -- -D warnings`
  - `cargo gc run ...`
- **参数位置**：`cargo gc` 自身参数放在 Cargo 子命令之前，其它参数与 `--` 之后的参数照常传递给 Cargo：
  - `cargo gc --keep 4 build`
  - `cargo gc +nightly build`
  - `cargo gc run -p <crate> -- --flag`
- **空间清理规范**：
  - 需要手动回收当前工作区构建空间时运行 `cargo gc`；清理旧有未追踪产物前先运行 `cargo gc --unused --dry-run` 确认，再执行 `cargo gc --unused`。
  - **不要使用 `cargo clean` 释放空间**，以免误删下次构建仍需复用的缓存。

---

## 4. 文件与代码搜索：优先使用 `fff`

- 查找工作区文件与检索代码内容时，优先使用 **`fff`**（如 `fff` MCP 工具 `find_files`、`grep`、`multi_grep` 或可用的 `fff` CLI），替代 `rg`（ripgrep）、`grep`、`find` 等传统遍历命令。
- 定位代码时先用 `fff` 快速锁定相关文件与行范围，再按需读取目标片段，避免盲目扫描目录或整文件读取。
- 仅当当前 Agent 环境未接入 `fff` 时，才回退到宿主内置搜索工具或常规 CLI 检索。


## 5. Rust 编码规范（精简自 Google Rust Style Guide）

### 通用原则
- 遵循官方 Rust Style Guide 与 API Guidelines，统一使用 `rustfmt` 格式化，不随意使用 `#[rustfmt::skip]`。
- 可读性与可维护性优先于“写起来方便”；应用代码优先简单直接，避免过早抽象。

### 模块与导入
- 叶子模块按主类型命名；非叶子模块只放 `mod` 声明和重导出，不写业务实现。
- 禁止 glob 通配符导入（`use super::*`、枚举方法内 `use Enum::*`、非叶子模块 `pub use sub::*` 除外）。
- 单条 `use` 语句只从一个模块导入，避免嵌套路径（如禁用 `use foo::{Foo, bar::Bar}`）。
- 类型与 Trait 导入后无前缀使用；跨模块顶层函数保留模块前缀调用（如 `mem::transmute`）；Trait 尽量在函数体内部局部导入。

### 所有权与函数接口
- 优先使用唯一所有权与借用，避免过早引入 `Rc`/`Arc`，不要用 `.clone()` 替代合理的借用设计。
- 不可变引用参数直接使用底层引用：用 `&str`、`&[T]`、`&T`、`Option<&T>` 代替 `&String`、`&Vec<T>`、`&Box<T>`、`&Option<T>`。
- 库代码优先接收/返回迭代器而非 `Vec<T>`；含义不直观的 `bool` 参数改用 `enum`。
- 公开的枚举和公有字段结构体按需加 `#[non_exhaustive]`；纯函数、错误类型和惰性类型加 `#[must_use]`。

### 类型、Trait 与宏
- 需要类型安全或独立语义时使用 Newtype 而非类型别名；优先使用具名字段结构体而非元组。
- 优先使用 `#[derive()]` 和标准库 Trait（如 `FromStr`、`Default`）；库代码优先用泛型而非 `dyn Trait`。
- 尽量不使用宏，优先级：常规 Rust 代码 > `macro_rules!` > 其他代码生成 > `proc_macro`。

### 错误处理与安全
- 严格区分错误机制：`Option`（原因明显的缺失/失败）、`Result`（需上下文的可恢复错误）、`panic!`（代码 Bug 或违反不变量）。
- 禁止调用 `panic::catch_unwind`，禁止使用 unstable 特性，禁止在 `main()` 之前执行代码。
- 非必要不写 `unsafe`；必须使用时需隔离封装在安全抽象内，并写明 `SAFETY:` 注释与技术理由。

### 实现习惯
- 避免过度依赖类型推导：`.into()`、`.parse()` 及复杂迭代器结果应在变量声明处显式标明类型。
- 用模式匹配（`if let`）代替“先检查再 `unwrap`”；必须 panic 时用 `expect()` 代替 `unwrap()`，`assert!` 附带清晰上下文。
- 涉及条件分支或修改外部状态时直接用 `for` 循环，避免复杂迭代器链，不要把链式调用写在 `for` 循环头部。
- 拼接超过两个字符串或进行模板替换时，优先使用 `format!` / `write!`。
- 为公开 API 编写 `///` 文档注释（模块级用 `//!`），务必说明可能的 panic 条件和 `unsafe` 不变量。
