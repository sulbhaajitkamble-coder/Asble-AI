# Asble AI: install the terminal chat on Windows 10 or 11 with one command, for this Windows user
# only (no administrator rights).  Paste this into Command Prompt (cmd) or PowerShell:
#
#   powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; irm https://raw.githubusercontent.com/sulbhaajitkamble-coder/Asble-AI/main/install.ps1 | iex"
#
# Two kinds of installation (the choice is remembered, so later updates keep it):
#   full    (the default) the model runs on this computer: Python, PyTorch, Asble, the pinned
#           Qwen2.5-1.5B-Instruct (about 3.1 GB) and this project's LoRA adapter (66 MB);
#   client  this computer talks to your Asble server, where the model runs: Python and Asble's
#           terminal client only (about 100 MB; no PyTorch, no model).  Before the command, type
#              set ASBLE_MODE=client             in Command Prompt, or
#              $env:ASBLE_MODE='client'          in PowerShell
#           (it holds for that window only).
# What to do is chosen the same way, with ASBLE_ACTION (set ASBLE_ACTION=repair, for example):
#   update     (the default) install, or update the code to the newest version;
#   repair     build the Python environment again and put the asble command back; nothing else changes;
#   rollback   go back to the code from before the last update (doing it again goes forward);
#   uninstall  remove the program and take the asble command off your Path.  Your models,
#              settings, conversations and server keys stay in %LOCALAPPDATA%\Asble; delete that
#              folder to remove them too.
#
# A full installation, everything in %LOCALAPPDATA%\Asble:
#   1. finds Python 3.10 to 3.13, or installs Python 3.12 for this user with winget;
#   2. downloads Asble's code from GitHub into %LOCALAPPDATA%\Asble\src; the code it replaces is
#      kept in src.previous, for a rollback;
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
# A client installation does steps 1, 2, 3 (without PyTorch) and 6, then starts the chat with your
# server (asble remote chat) or, before one is set up, says how to connect to it.
# Running the same command again updates the code; nothing is downloaded twice, and the models,
# settings, conversations, history and keys are never touched.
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
    $Previous = Join-Path $Root 'src.previous'
    $Venv = Join-Path $Root 'venv'
    $Model = Join-Path $Root 'model'
    $Bin = Join-Path $Root 'bin'
    $Marker = Join-Path $Root '.installed-by-asble-install-ps1'
    $ClientMarker = Join-Path $Root '.asble-client'
    $VersionName = '.asble-version'  # in the code folder: the commit it was downloaded at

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

    # A Path value with $Dir added once, or taken out; entries are compared without case and
    # without a trailing backslash, as Windows does.
    function Get-PathWith([string]$PathValue, [string]$Dir) {
        $entries = @($PathValue -split ';' | Where-Object { $_ })
        $known = @($entries | ForEach-Object { $_.TrimEnd('\') })
        if ($known -notcontains $Dir.TrimEnd('\')) { $entries += $Dir }
        return ($entries -join ';')
    }

    function Get-PathWithout([string]$PathValue, [string]$Dir) {
        $entries = @($PathValue -split ';' | Where-Object { $_ -and ($_.TrimEnd('\') -ne $Dir.TrimEnd('\')) })
        return ($entries -join ';')
    }

    # Adds $Dir to this user's Path in the registry (or takes it out with -Remove), keeping the
    # value's type, so that entries written as %VARIABLE% stay that way.  True if it changed.
    function Update-UserPath([string]$Dir, [switch]$Remove) {
        $envKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
        try {
            $old = [string]$envKey.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            if ($Remove) { $new = Get-PathWithout $old $Dir } else { $new = Get-PathWith $old $Dir }
            if ($new -eq $old) { return $false }
            $kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
            if ($envKey.GetValueNames() -contains 'Path') { $kind = $envKey.GetValueKind('Path') }
            $envKey.SetValue('Path', $new, $kind)
        } finally {
            $envKey.Close()
        }
        # Setting a user variable through .NET tells Windows that the environment changed, so that
        # windows opened from now on see the new Path; the helper variable is removed again.
        [Environment]::SetEnvironmentVariable('ASBLE_INSTALL_REFRESH', '1', 'User')
        [Environment]::SetEnvironmentVariable('ASBLE_INSTALL_REFRESH', $null, 'User')
        return $true
    }

    function Remove-Folder([string]$Path) {
        if (-not (Test-Path $Path)) { return }
        try {
            Remove-Item -Recurse -Force -Path $Path
        } catch {
            Stop-Install "$Path could not be removed ($($_.Exception.Message)). Close every window that runs asble, then run this again."
        }
    }

    # The commit the code in $Folder was downloaded at, or 'an unknown version'.
    function Get-CodeVersion([string]$Folder) {
        $file = Join-Path $Folder $VersionName
        if (Test-Path $file) {
            $text = ([string](Get-Content -Path $file -TotalCount 1)).Trim()
            if ($text -match '^[0-9a-f]{40}$') { return $text }
        }
        return 'an unknown version'
    }

    function Get-ShortVersion([string]$Version) {
        if ($Version -match '^[0-9a-f]{40}$') { return $Version.Substring(0, 12) }
        return $Version
    }

    $Action = ([string]$env:ASBLE_ACTION).Trim().ToLowerInvariant()
    if (-not $Action -or $Action -eq 'install') { $Action = 'update' }
    if (@('update', 'repair', 'rollback', 'uninstall') -notcontains $Action) {
        Stop-Install "ASBLE_ACTION is '$Action'; it can be update, repair, rollback or uninstall"
    }
    $Mode = ([string]$env:ASBLE_MODE).Trim().ToLowerInvariant()
    if (-not $Mode) {
        $Mode = 'full'
        if (Test-Path $ClientMarker) { $Mode = 'client' }
    }
    if (@('full', 'client') -notcontains $Mode) { Stop-Install "ASBLE_MODE is '$Mode'; it can be full or client" }
    $Client = $Mode -eq 'client'

    if ($Action -eq 'uninstall') {
        if (-not (Test-Path $Marker)) {
            Write-Host "Asble is not installed in $Root; nothing was changed."
            return
        }
        Write-Host "Removing Asble's program from $Root ..."
        foreach ($dir in @($Bin, $Venv, $Src, $Previous, (Join-Path $Root 'src.download'), (Join-Path $Root 'src.swap'))) {
            Remove-Folder $dir
        }
        if (Update-UserPath $Bin -Remove) { Write-Host "took $Bin off your Path" }
        if (Test-Path $ClientMarker) { Remove-Item -Force $ClientMarker }
        Write-Host ''
        Write-Host 'Asble was removed: the asble command, its Python environment and its code.' -ForegroundColor Green
        Write-Host "Kept in ${Root}: the models, the adapter, settings, conversations, history and server keys."
        Write-Host '  install again later with the same command (it uses what was kept), or'
        Write-Host "  delete the folder $Root to remove them too."
        return
    }

    $Total = 6
    if ($Client) { $Total = 4 }
    Write-Host "Asble AI installer ($Mode installation, $Action): everything goes into $Root"
    if ((Test-Path $Root) -and -not (Test-Path $Marker) -and (Get-ChildItem -Force -Path $Root | Select-Object -First 1)) {
        Stop-Install "$Root already holds files that this installer did not create; nothing was changed."
    }
    New-Item -ItemType Directory -Force -Path $Root | Out-Null
    if (-not (Test-Path $Marker)) { New-Item -ItemType File -Path $Marker | Out-Null }

    Write-Step "1/$Total this computer and Python"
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
    if (-not $Client) {
        if ($totalKB -and $totalKB -lt 4MB) { Stop-Install 'at least 4 GB of memory is needed (the model alone takes about 3.1 GB); a client installation needs much less (ASBLE_MODE=client)' }
        if ($freeKB -and $freeKB -lt 4MB) { Write-Host 'warning: under 4 GB of memory is free right now; close other programs if the chat is slow to start' }
    }
    $needGB = 1
    if (-not $Client) {
        $needGB = 2
        if (-not (Test-Path (Join-Path $Model 'metadata.json'))) { $needGB = 9 }
    }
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

    Write-Step "2/$Total Asble's code in $Src"
    if ($Action -eq 'rollback') {
        if (-not (Test-Path (Join-Path $Previous 'pyproject.toml'))) {
            Stop-Install "no earlier version of the code is kept in $Previous (one is kept at each update that changes the code)"
        }
        $swap = Join-Path $Root 'src.swap'
        Remove-Folder $swap
        if (Test-Path $Src) { Move-Item -Path $Src -Destination $swap }
        Move-Item -Path $Previous -Destination $Src
        if (Test-Path $swap) { Move-Item -Path $swap -Destination $Previous }
        Write-Host ('rolled the code back to {0}; the code you had ({1}) is kept in {2}, so a rollback again goes forward' -f (Get-ShortVersion (Get-CodeVersion $Src)), (Get-ShortVersion (Get-CodeVersion $Previous)), $Previous)
        Write-Host 'models, settings, conversations and keys were not touched'
    } else {
        # The newest commit, so that an unchanged version is not downloaded again; without it
        # (no network, or GitHub's limit of requests), the newest code is downloaded anyway.
        $latest = $null
        try {
            $latest = [string](Invoke-RestMethod -Uri "https://api.github.com/repos/$Owner/$Repo/branches/$Branch").commit.sha
        } catch {
            $latest = $null
        }
        if ($latest -notmatch '^[0-9a-f]{40}$') { $latest = $null }
        $installed = Get-CodeVersion $Src
        if ($latest -and $installed -eq $latest -and (Test-Path (Join-Path $Src 'pyproject.toml'))) {
            Write-Host "the code is already the newest version ($(Get-ShortVersion $latest))"
        } else {
            $incoming = Join-Path $Root 'src.download'
            try {
                Remove-Folder $incoming
                New-Item -ItemType Directory -Path $incoming | Out-Null
                $zip = Join-Path $incoming 'code.zip'
                $url = "https://github.com/$Owner/$Repo/archive/refs/heads/$Branch.zip"
                if ($latest) { $url = "https://github.com/$Owner/$Repo/archive/$latest.zip" }
                Write-Host 'downloading the code from GitHub ...'
                Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
                Expand-Archive -Path $zip -DestinationPath $incoming
                $top = Get-ChildItem -Path $incoming -Directory | Select-Object -First 1
                if (-not $top -or -not (Test-Path (Join-Path $top.FullName 'pyproject.toml'))) {
                    Stop-Install 'the downloaded code does not look like Asble'
                }
                $version = 'unknown'
                if ($latest) { $version = $latest }
                Set-Content -Path (Join-Path $top.FullName $VersionName) -Value $version -Encoding Ascii
                if (Test-Path (Join-Path $Src 'pyproject.toml')) {
                    Remove-Folder $Previous
                    Move-Item -Path $Src -Destination $Previous
                    Write-Host "the code it replaces ($(Get-ShortVersion $installed)) is kept in $Previous (ASBLE_ACTION=rollback goes back to it)"
                } else {
                    Remove-Folder $Src
                }
                Move-Item -Path $top.FullName -Destination $Src
                Write-Host "installed the code at $(Get-ShortVersion (Get-CodeVersion $Src))"
            } catch {
                if (-not (Test-Path (Join-Path $Src 'pyproject.toml'))) { throw }
                Write-Host "warning: the code could not be updated ($($_.Exception.Message)); using the installed version"
            } finally {
                if (Test-Path $incoming) { Remove-Item -Recurse -Force $incoming }
            }
        }
    }

    Write-Step "3/$Total Python environment in $Venv"
    if ($Action -eq 'repair' -and (Test-Path $Venv)) {
        Write-Host 'removing the Python environment, to build it again (models, settings and conversations are kept) ...'
        Remove-Folder $Venv
    }
    $vpy = Join-Path $Venv 'Scripts\python.exe'
    if (-not (Test-Path $vpy)) { Invoke-Checked 'creating the Python environment' $python @('-m', 'venv', $Venv) }
    & $vpy -m pip install --quiet --disable-pip-version-check --upgrade pip
    if ($LASTEXITCODE -ne 0) { Write-Host 'warning: pip could not be updated; continuing with the installed pip' }
    if ($Client) {
        Write-Host "installing Asble's terminal client (with numpy, PyYAML, jsonschema, rich, prompt_toolkit and httpx from pypi.org; no PyTorch) ..."
        Invoke-Checked 'installing Asble' $vpy @('-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', ($Src + '[cli]'))
    } else {
        & $vpy -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(''torch'') else 1)'
        if ($LASTEXITCODE -eq 0) {
            Write-Host 'PyTorch is already installed'
        } else {
            Write-Host 'installing PyTorch, CPU build (about 200 MB), from download.pytorch.org ...'
            Invoke-Checked 'installing PyTorch' $vpy @('-m', 'pip', 'install', '--disable-pip-version-check', '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch>=2.4')
        }
        Write-Host 'installing Asble (with numpy, PyYAML, jsonschema, tokenizers, rich, prompt_toolkit and httpx from pypi.org) ...'
        Invoke-Checked 'installing Asble' $vpy @('-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', ($Src + '[tokenizers,cli]'))
    }
    Invoke-Checked 'installing Asble' $vpy @('-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--force-reinstall', '--no-deps', $Src)
    $check = 'import foundation_model.app.cli, httpx'
    if (-not $Client) { $check = 'import torch, httpx, foundation_model.app.cli, foundation_model.interop.base_model' }
    & $vpy -c $check
    if ($LASTEXITCODE -ne 0) {
        Stop-Install 'the Python environment does not work. Run this command again with $env:ASBLE_ACTION=''repair''; at the start.'
    }

    $step = 4
    if (-not $Client) {
        Write-Step "4/$Total model in $Model"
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

        Write-Step "5/$Total fine-tuned adapter"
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
        $step = 6
    }

    Write-Step "$step/$Total the asble command"
    New-Item -ItemType Directory -Force -Path $Bin | Out-Null
    $command = Join-Path $Bin 'asble.exe'
    try {
        Copy-Item -Force -Path (Join-Path $Venv 'Scripts\asble.exe') -Destination $command
    } catch {
        if (-not (Test-Path $command)) { throw }
        Write-Host "warning: $command is in use (is a chat open?); the installed one stays"
    }
    if (Update-UserPath $Bin) { Write-Host "added $Bin to your Path: new Command Prompt windows know the asble command" }
    if ((Get-PathWith $env:Path $Bin) -ne $env:Path) { $env:Path = Get-PathWith $env:Path $Bin }
    if ($Client) {
        if (-not (Test-Path $ClientMarker)) { New-Item -ItemType File -Path $ClientMarker | Out-Null }
    } elseif (Test-Path $ClientMarker) {
        Remove-Item -Force $ClientMarker
    }

    Write-Host ''
    if ($Client) {
        # The servers this computer knows; `remote list --json` prints a JSON list.
        $listed = (& $command remote list --json) -join "`n"
        $servers = 0
        if ($LASTEXITCODE -eq 0 -and $listed) {
            try { $servers = @($listed | ConvertFrom-Json | ForEach-Object { $_ }).Count } catch { $servers = 0 }
        }
        if ($servers -gt 0) {
            Write-Host 'Starting the chat with your Asble server. /help lists the commands, /exit quits.' -ForegroundColor Green
            Write-Host 'Next time, open a new Command Prompt window and type:  asble remote chat'
            Write-Host ''
            & $command remote chat
            return
        }
        Write-Host 'This computer is set up as a client: the model runs on your Asble server, not here.' -ForegroundColor Green
        Write-Host 'Connect it to the server once (docs/VPS_DEPLOYMENT.md):'
        Write-Host '  1. on the server, create a key for this computer:  sudo asble server keys create laptop'
        Write-Host '     (the key is shown once: copy it)'
        Write-Host '  2. in a second window, keep a tunnel to the server open:  ssh -N -L 8000:127.0.0.1:8000 root@YOUR-SERVER'
        Write-Host '  3. in a new Command Prompt window:  asble remote add vps http://127.0.0.1:8000'
        Write-Host '     (it asks for the key; paste it and press Enter)'
        Write-Host '  4. then talk to it:  asble remote chat'
        return
    }
    Write-Host 'Starting the chat. Type a message and press Enter; /help lists the commands, /exit quits.' -ForegroundColor Green
    Write-Host 'Next time, open a new Command Prompt window and type:  asble'
    Write-Host ''
    & $command
}
