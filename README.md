# 书页动起来 · shuye-donghua

让绘本、插画、漫画、海报里**印着的人和动物**动起来：挥手、对口型说话、眨眼、砸门、从纸上跳出来。

给 Codex、Claude Code 这类能在电脑上跑脚本的 AI 用的 skill。只挪原画自己的像素，不用 AI 重画，所以画风就是原书的，也不花任何生成积分。

![演示：自己画的小熊挥手、说话、从纸上跳出来](docs/demo.gif)

## 安装

最省事：把这个仓库的链接发给你的 AI，说“帮我装上这个 skill”。

自己装：

```bash
# Codex
git clone https://github.com/guojindi910-lang/shuye-donghua ~/.agents/skills/shuye-donghua

# Claude Code
git clone https://github.com/guojindi910-lang/shuye-donghua ~/.claude/skills/shuye-donghua
```

不会用 git 就点页面上的 **Code → Download ZIP**，解压后把文件夹改名为 `shuye-donghua`，放到上面的位置。装好后新开一个对话。

第一次用还需要 [ffmpeg](https://ffmpeg.org) 和几个 Python 库（约 100 MB）：

```bash
python3 -m venv ~/.venvs/shuye-donghua
~/.venvs/shuye-donghua/bin/pip install opencv-python-headless numpy pillow pypdf
```

## 怎么用

把书的 PDF 或清楚的图片放进一个文件夹，在那里打开 AI，直接说：

> 让这页左边的小熊挥手，说一句“你好呀”，竖屏 4 秒。配音用 你好.wav。

第一版动作通常偏小，补一句“动作再大一点，说话的时候镜头推近”。

想先看看效果，跑一遍自带的示例：

```bash
S=~/.agents/skills/shuye-donghua/scripts   # Claude Code 换成 ~/.claude/skills/…
sh "$S/run.sh" 示例 示例
sh "$S/run.sh" 出片 示例/配置.json 示例/成片.mp4
```

## 能做什么，做不了什么

| 能做 | 做不了 |
|---|---|
| 点头、挥手、砸门、摆尾、发抖、呼吸、眨眼 | 转身、换角度、走远走近 |
| 跟着配音张嘴 | 画里没有的表情 |
| 蹦起来、跳出纸面、再跳回去 | 补出被书边或别人挡住的身体 |
| 对白框、镜头推近、平移 | 把很糊的图变清楚 |

- 只能聊天的网页版 AI 用不了：它要能跑脚本，还要能看图。
- 在 Mac 上用 Codex 和 Claude Code 试过。Windows 没试过，至少要有 Git Bash 这类能跑 `sh` 的环境。

## 它怎么工作

一个镜头写一份 `配置.json`，AI 负责看图量坐标、设计动作、检查画面，脚本负责抠图、补底、变形、口型和出片。字段说明在 [references/config.md](references/config.md)，常见毛病在 [references/troubleshooting.md](references/troubleshooting.md)。

## 用之前

- 画是别人画的，发布之前先确认你有权使用。
- 真人照片先征得本人同意，别让人“说”没说过的话。
- 本仓库不含任何出版物的图片，演示里的小熊是脚本画的。

## 许可

[MIT](LICENSE)：可以免费用、改、商用，保留署名就行。
