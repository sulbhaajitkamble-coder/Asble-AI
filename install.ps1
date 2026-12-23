# Asble AI: install and start the terminal chat on Windows 10 or 11 with one command.  Paste this
# into Command Prompt (cmd) or PowerShell:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; irm https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.ps1 | iex"
#
# Everything goes into %LOCALAPPDATA%\Asble, for this Windows user only (no administrator rights):
#   1. finds Python 3.10 to 3.13, or installs Python 3.12 for this user with winget;
#   2. downloads Asble's code from GitHub into %LOCALAPPDATA%\Asble\src;
#   3. creates a Python environment in %LOCALAPPDATA%\Asble\venv with PyTorch (CPU build, from
#      download.pytorch.org) and Asble with its dependencies (from pypi.org);
#   4. downloads the pinned Qwen2.5-1.5B-Instruct (about 3.1 GB from huggingface.co, Apache-2.0
#      licence, each file checked against a recorded SHA-256 hash) into %LOCALAPPDATA%\Asble\model;
#      an installed model is checked, never replaced;
#   5. downloads the LoRA adapter this project fine-tuned for that model (Run 2: 66 MB from
#      github.com, Apache-2.0, checked against pinned SHA-256 hashes) into %LOCALAPPDATA%\Asble\adapter.
#      `asble --no-adapter` answers without it.  To skip the download, first run
#      `set ASBLE_NO_ADAPTER=1` (Command Prompt) or `$env:ASBLE_NO_ADAPTER='1'` (PowerShell);
#   6. adds the `asble` command for this user and starts the chat.
# Running the same command again updates the code and starts the chat; nothing is downloaded
# twice.  Afterwards, typing `asble` in a new Command Prompt window is enough.
#
# To remove it: delete the folder %LOCALAPPDATA%\Asble, then remove %LOCALAPPDATA%\Asble\bin
# from your user Path (Start menu: "Edit environment variables for your account").
#
# This file is plain ASCII on purpose: `irm | iex` may decode a download with the wrong charset.

& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is much faster without its progress bar
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $Owner = 'sulbhaajitkamble-coder'
    $Repo = 'Asble-AI'
    $Branch = 'main'
    $Root = Join-Path $env:LOCALAPPDATA 'Asble'
    $Src = Join-Path $Root 'src'
    $Venv = Join-Path $Root 'venv'
    $Model = Join-Path $Root 'model'
    $Bin = Join-Path $Root 'bin'
    $Marker = Join-Path $Root '.installed-by-asble-install-ps1'

    function Write-Step([string]$Text) {
        Write-Host ''
        Write-Host "== $Text" -ForegroundColor Cyan
    }

    function Stop-Install([string]$Text) {
        throw "Asble install stopped: $Text"
    }

    # Native programs do not raise PowerShell errors: check the exit code of each one.
    function Invoke-Checked([string]$What, [string]$Exe, [string[]]$Arguments) {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { Stop-Install "$What failed (exit code $LASTEXITCODE)" }
    }

    # The full path of a Python 3.10 to 3.13 that $Exe starts, or $null.  The Microsoft Store
    # placeholder python.exe and a py launcher without that version both count as none.  So does
    # Python from the Microsoft Store: Windows keeps the files it writes under AppData in a private
    # folder that other programs, this installer included, cannot see.
    function Get-Python([string]$Exe, [string[]]$PreArguments) {
        if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $null }
        $code = 'import sys; v = sys.version_info[:2]; store = ''WindowsApps'' in sys.executable + sys.base_prefix; print(sys.executable) if (3, 10) <= v <= (3, 13) and not store else sys.exit(3)'
        $saved = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $out = & $Exe @PreArguments -c $code 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) { return ([string]($out | Select-Object -Last 1)).Trim() }
        } catch {
            return $null
        } finally {
            $ErrorActionPreference = $saved
        }
        return $null
    }

    Write-Host "Asble AI installer: everything goes into $Root"
    if ((Test-Path $Root) -and -not (Test-Path $Marker) -and (Get-ChildItem -Force -Path $Root | Select-Object -First 1)) {
        Stop-Install "$Root already holds files that this installer did not create; nothing was changed."
    }
    New-Item -ItemType Directory -Force -Path $Root | Out-Null
    if (-not (Test-Path $Marker)) { New-Item -ItemType File -Path $Marker | Out-Null }

    Write-Step '1/6 this computer and Python'
    $totalKB = $null
    $freeKB = $null
    try {
        $os = Get-CimInstance Win32_OperatingSystem
        $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
        $totalKB = [double]$os.TotalVisibleMemorySize
        $freeKB = [double]$os.FreePhysicalMemory
        Write-Host ('memory: {0:N1} GB, of which {1:N1} GB is free now; processor: {2}' -f ($totalKB / 1MB), ($freeKB / 1MB), $cpu)
    } catch {
        Write-Host 'could not read the memory size; continuing'
    }
    if ($totalKB -and $totalKB -lt 4MB) { Stop-Install 'at least 4 GB of memory is needed (the model alone takes about 3.1 GB)' }
    if ($freeKB -and $freeKB -lt 4MB) { Write-Host 'warning: under 4 GB of memory is free right now; close other programs if the chat is slow to start' }
    $needGB = 2
    if (-not (Test-Path (Join-Path $Model 'metadata.json'))) { $needGB = 9 }
    $freeDiskGB = $null
    try {
        $drive = Get-PSDrive -Name $Root.Substring(0, 1)
        $freeDiskGB = [math]::Floor($drive.Free / 1GB)
        Write-Host "free disk space on drive $($drive.Name): $freeDiskGB GB (this needs about $needGB GB)"
    } catch {
        Write-Host 'could not read the free disk space; continuing'
    }
    if ($null -ne $freeDiskGB -and $freeDiskGB -lt $needGB) {
        Stop-Install "about $needGB GB of free disk space is needed on the drive that holds $Root; $freeDiskGB GB is free."
    }

    $python = $null
    foreach ($version in @('3.12', '3.13', '3.11', '3.10')) {
        if (-not $python) { $python = Get-Python 'py' @("-$version") }
    }
    if (-not $python) { $python = Get-Python 'python' @() }
    $userPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (-not $python -and (Test-Path $userPython)) { $python = Get-Python $userPython @() }
    if (-not $python) {
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
            Stop-Install 'Python 3.12 is needed (the Microsoft Store version does not work for this). Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run this command again.'
        }
        Write-Host 'installing Python 3.12 for this Windows user with winget ...'
        & winget install --id Python.Python.3.12 --exact --scope user --silent --accept-package-agreements --accept-source-agreements
        if (Test-Path $userPython) { $python = Get-Python $userPython @() }
        if (-not $python) {
            Stop-Install 'Python 3.12 could not be installed with winget. Install it from https://www.python.org/downloads/, then run this command again.'
        }
    }
    Write-Host "using Python: $python"

    Write-Step "2/6 Asble's code in $Src"
    $incoming = Join-Path $Root 'src.download'
    try {
        if (Test-Path $incoming) { Remove-Item -Recurse -Force $incoming }
        New-Item -ItemType Directory -Path $incoming | Out-Null
        $zip = Join-Path $incoming 'code.zip'
        Write-Host 'downloading the code from GitHub ...'
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/$Owner/$Repo/archive/refs/heads/$Branch.zip" -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $incoming
        $top = Get-ChildItem -Path $incoming -Directory | Select-Object -First 1
        if (-not $top -or -not (Test-Path (Join-Path $top.FullName 'pyproject.toml'))) {
            Stop-Install 'the downloaded code does not look like Asble'
        }
        if (Test-Path $Src) { Remove-Item -Recurse -Force $Src }
        Move-Item -Path $top.FullName -Destination $Src
    } catch {
        if (-not (Test-Path (Join-Path $Src 'pyproject.toml'))) { throw }
        Write-Host "warning: the code could not be updated ($($_.Exception.Message)); using the installed version"
    } finally {
        if (Test-Path $incoming) { Remove-Item -Recurse -Force $incoming }
    }

    Write-Step "3/6 Python environment in $Venv"
    $vpy = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $vpy)) { Invoke-Checked 'creating the Python environment' $python @('-m', 'venv', $Venv) }
    & $vpy -m pip install --quiet --disable-pip-version-check --upgrade pip
    if ($LASTEXITCODE -ne 0) { Write-Host 'warning: pip could not be updated; continuing with the installed pip' }
    & $vpy -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(''torch'') else 1)'
    if ($LASTEXITCODE -eq 0) {
        Write-Host 'PyTorch is already installed'
    } else {
        Write-Host 'installing PyTorch, CPU build (about 200 MB), from download.pytorch.org ...'
        Invoke-Checked 'installing PyTorch' $vpy @('-m', 'pip', 'install', '--disable-pip-version-check', '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch>=2.4')
    }
    Write-Host 'installing Asble (with numpy, PyYAML, jsonschema, tokenizers, rich and prompt_toolkit from pypi.org) ...'
    Invoke-Checked 'installing Asble' $vpy @('-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', ($Src + '[tokenizers,cli]'))
    Invoke-Checked 'installing Asble' $vpy @('-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--force-reinstall', '--no-deps', $Src)
    & $vpy -c 'import torch, foundation_model.chat_cli, foundation_model.interop.base_model'
    if ($LASTEXITCODE -ne 0) {
        Stop-Install "the Python environment does not work. Delete the folder $Venv and run this command again."
    }

    Write-Step "4/6 model in $Model"
    $fm = Join-Path $Venv 'Scripts\fm.exe'
    if (Test-Path (Join-Path $Model 'metadata.json')) {
        Write-Host 'checking the installed model against the pinned hashes (this reads 3.1 GB) ...'
        & $fm model verify-base $Model | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Stop-Install "$Model is not exactly the pinned base model; it was left untouched. Details: `"$fm`" model verify-base `"$Model`""
        }
        Write-Host 'model verified: Qwen2.5-1.5B-Instruct, byte-identical to the import that was evaluated'
    } else {
        Invoke-Checked 'downloading and importing the model' $fm @('model', 'fetch-base', '--download-dir', (Join-Path $Root 'download'), '--out', $Model, '--i-approve-download', '--remove-download')
    }

    Write-Step '5/6 fine-tuned adapter'
    $adapter = Join-Path $Root 'adapter'
    if (Test-Path (Join-Path $adapter 'adapter_config.json')) {
        Write-Host "keeping the adapter in $adapter (asble --no-adapter answers without it)"
    } elseif ($env:ASBLE_NO_ADAPTER -eq '1') {
        Write-Host 'no adapter (ASBLE_NO_ADAPTER=1): asble answers with the base model as published'
    } else {
        Write-Host 'downloading the LoRA adapter this project fine-tuned for the model (66 MB from github.com) ...'
        & (Join-Path $Venv 'Scripts\asble.exe') --home $Root pull medium --yes --plain
        if ($LASTEXITCODE -ne 0) { Write-Host 'warning: the adapter could not be installed; asble answers with the base model as published' }
    }

    Write-Step '6/6 the asble command'
    New-Item -ItemType Directory -Force -Path $Bin | Out-Null
    $command = Join-Path $Bin 'asble.exe'
    try {
        Copy-Item -Force -Path (Join-Path $Venv 'Scripts\asble.exe') -Destination $command
    } catch {
        if (-not (Test-Path $command)) { throw }
        Write-Host "warning: $command is in use (is a chat open?); the installed one stays"
    }
    # Add $Bin to this user's Path in the registry, keeping the value's type, so that entries
    # written as %VARIABLE% stay that way.
    $envKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    try {
        $userPath = [string]$envKey.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        $entries = @($userPath -split ';' | Where-Object { $_ })
        if ($entries -notcontains $Bin) {
            $kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
            if ($envKey.GetValueNames() -contains 'Path') { $kind = $envKey.GetValueKind('Path') }
            $envKey.SetValue('Path', (($entries + $Bin) -join ';'), $kind)
            # Setting a user variable through .NET tells Windows that the environment changed, so that
            # windows opened from now on see the new Path; the helper variable is removed again.
            [Environment]::SetEnvironmentVariable('ASBLE_INSTALL_REFRESH', '1', 'User')
            [Environment]::SetEnvironmentVariable('ASBLE_INSTALL_REFRESH', $null, 'User')
            Write-Host "added $Bin to your Path: new Command Prompt windows know the asble command"
        }
    } finally {
        $envKey.Close()
    }
    if (($env:Path -split ';') -notcontains $Bin) { $env:Path = "$env:Path;$Bin" }

    Write-Host ''
    Write-Host 'Starting the chat. Type a message and press Enter; /help lists the commands, /exit quits.' -ForegroundColor Green
    Write-Host 'Next time, open a new Command Prompt window and type:  asble'
    Write-Host ''
    & $command
}
