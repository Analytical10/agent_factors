# No arguments: interactive Codex. With arguments: sandboxed Python.
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if ($project -ne 'D:\Users\vm200\Desktop\factor_backtest_agent') { throw 'Unexpected project path' }
$prefix = 'D:\Users\vm200\miniforge3\envs\quant_agent_env'
$python = Join-Path $prefix 'python.exe'
$codex = (Get-Command codex.exe -CommandType Application).Source
if (!(Test-Path -LiteralPath $python)) { throw 'Agent Python missing' }
$policy = @('-c','windows.sandbox="unelevated"',
    '-c','sandbox_mode="workspace-write"', '-c','approval_policy="never"',
    '-c','sandbox_workspace_write.writable_roots=[]',
    '-c','sandbox_workspace_write.exclude_slash_tmp=true',
    '-c','sandbox_workspace_write.exclude_tmpdir_env_var=true',
    '-c','sandbox_workspace_write.network_access=false')
$saved = @{}
foreach ($key in 'PATH','CONDA_PREFIX','CONDA_DEFAULT_ENV','INDUSTRY_FILE','PYTHONUTF8','TEMP','TMP','TMPDIR','MPLCONFIGDIR','PIP_CACHE_DIR','PYTHONNOUSERSITE','PYTHONHOME','PYTHONPATH') {
    $saved[$key] = [Environment]::GetEnvironmentVariable($key)
}
Push-Location -LiteralPath $project
try {
    $env:PYTHONNOUSERSITE='1'
    $env:PYTHONPATH=$null
    $env:PYTHONHOME=$null
    $env:TEMP=$env:TMP=$env:TMPDIR="$project\.agent_runtime\tmp"
    $env:MPLCONFIGDIR="$project\.cache\mpl"
    $env:PIP_CACHE_DIR="$project\.agent_runtime\pip"
    $env:CONDA_PREFIX=$prefix
    $env:CONDA_DEFAULT_ENV='quant_agent_env'
    $env:INDUSTRY_FILE="$project\.agent_runtime\zx_ind1.h5"
    $env:PYTHONUTF8='1'
    if ($args.Count -gt 0) {
        & $codex sandbox @policy -- $python -s @args
    } else {
        & $codex sandbox @policy -- $python -I -B '.codex\verify_access.py'
        if ($LASTEXITCODE -ne 0) { throw 'Sandbox preflight failed. No session started.' }
        & $codex @policy -C $project --sandbox workspace-write --ask-for-approval never
    }
    $code = $LASTEXITCODE
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
    Pop-Location
}
exit $code
