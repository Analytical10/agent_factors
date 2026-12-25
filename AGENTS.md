# 因子研究工作区

- 仅在 D:\Users\vm200\Desktop\factor_backtest_agent 内新增、修改、移动或删除文件。不得通过链接、外部工具、提权或修改权限扩大范围。保持 .codex、.git 和保护脚本不变。
- 原始 factor_backtest、factor_analysis、basic_data、min_data、共享盘和原 quant_env 只读。不要使用外部目录作为临时目录。不要添加 Git 远程或推送。
- 在此目录的专用 Codex 沙箱中，使用 `D:\Users\vm200\miniforge3\envs\quant_agent_env\python.exe -s` 执行脚本。专用环境 quant_agent_env 在项目外，仅供读取和运行，禁止从沙箱安装或更新依赖。不要在已受限的命令中嵌套启动 Codex。不要执行裸 python、pip 或 conda。
- 因子代码放在 factors，回测结果放在 results，缓存放在 .cache，临时文件放在 .agent_runtime/tmp。行业数据使用本地只读快照 .agent_runtime/zx_ind1.h5。不要改动已有行情。
- 启动其他会话前，先确认当前目录是唯一可写工作区。发现权限异常就停止写入并报告。
