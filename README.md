# LOD-Grasp 论文项目页

这是一个可直接在 VS Code 中编辑的静态网站。页面沿用 [MVPNet](https://nkrobotlab.github.io/MVPNet/) 的 Bulma 0.9.1 和 [Nerfies](https://nerfies.github.io/) 排版，模板按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 授权使用。标题、作者和总览图注使用 Google Sans，正文使用 Noto Sans。字体文件已放在 `static/fonts/`，离线打开也能使用。

## 本地预览

在 VS Code 中选择 **文件 → 打开文件夹**，打开 `paper-website`。用浏览器打开 `index.html` 即可查看网页和播放本地视频。保存修改后刷新浏览器。

## 更新内容

- 标题、作者、摘要、实验表格、图注和 BibTeX 都在 `index.html`。
- Bulma 和 MVPNet 原样式在 `static/css/bulma.min.css` 与 `static/css/mvpnet.css`。本页的字号适配、表格和视频区补充样式在 `static/css/index.css`。
- `static/images/` 放了用于网页展示的论文图。原图保留在 AuthorKit27 的 `Figures` 目录。
- `static/videos/` 保留了 6 类工具、12 个任务的两路 MP4。文件命名为 `工具-任务-视角.mp4`，视角分别为 `external` 和 `realsense`。
- Paper 暂时是不可点击的占位按钮。之后发布论文时，可以上传 PDF 或使用公开论文链接，再把 `index.html` 中的 Paper 按钮改为链接。
- 确认公开仓库、arXiv 或正式出版信息后，可在标题下方添加链接，并替换文末的 BibTeX 占位内容。

## 发布到 GitHub Pages

1. 登录 NKRobotLab，打开 [LOD-Grasp 仓库](https://github.com/NKRobotLab/LOD-Grasp)。空仓库可在 **Quick setup** 里点击 **uploading an existing file**。已有文件时，点 **Add file → Upload files**。
2. 把 `paper-website` 里的 `index.html`、`static/` 和 `README.md` 拖进去，提交到 `main`。这份站点文件不含论文 PDF。打开仓库首页时，应该能直接看到 `index.html` 和 `static/`。
3. 打开 [Settings → Pages](https://github.com/NKRobotLab/LOD-Grasp/settings/pages)，在 **Build and deployment** 里选择 **Deploy from a branch**，再选 `main` 和 `/(root)`，点击 **Save**。
4. 部署完成后，从 **Pages** 点击 **Visit site**。默认项目地址为 [nkrobotlab.github.io/LOD-Grasp/](https://nkrobotlab.github.io/LOD-Grasp/)，最终网址以 **Visit site** 显示为准。

也可以在 VS Code 中克隆 [LOD-Grasp 仓库](https://github.com/NKRobotLab/LOD-Grasp)，把上述文件复制到克隆目录内，通过 **源代码管理**提交并推送到 `main`。两种上传方式都使用同一套 Pages 设置。详情见 [GitHub Pages 文档](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)。
