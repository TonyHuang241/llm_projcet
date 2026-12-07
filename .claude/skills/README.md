# 项目 skill 库

这里放本项目专用的 skill：每份 skill 把一类反复出现的工作的做法和规范写下来，Claude Code 在本项目里工作时会自动发现并按需读取。

## 现有 skill

| skill | 用途 | 什么时候用 |
|---|---|---|
| [`stage-report`](stage-report/SKILL.md) | 阶段结果汇报 md 文档的撰写规范：只写实验设计和主要结果，公式后逐个解释符号，结果以展示为主 | 写或改阶段汇报、进展汇报、结果汇报一类的简短文档 |

## 怎么加一份新 skill

1. 新建目录 `.claude/skills/<skill 名>/`，名字用小写英文加连字符。
2. 在目录里写 `SKILL.md`，开头是 YAML：
   ```markdown
   ---
   name: <skill 名，与目录名相同>
   description: <做什么 + 什么情况下该用。Claude 只凭这一段决定要不要读这份 skill，所以触发的场景要写全>
   ---

   <正文：做法和规范，尽量说明每条规范的理由>
   ```
3. 正文较长时，把细节拆到同目录的 `references/`，模板等放 `assets/`，脚本放 `scripts/`，在 `SKILL.md` 里写明什么时候去读。
4. 在上面的表里登记一行。

`.claude/` 下只有 `skills/` 入 git（见 `.gitignore`），其余是本机配置。
