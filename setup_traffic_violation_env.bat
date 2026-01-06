@echo off
ECHO Setting up Traffic_Violation environment...

:: Remove existing environment if it exists
ECHO Removing existing Traffic_Violation environment...
call conda deactivate
call conda env remove -n Traffic_Violation

:: Create new environment with Python 3.9
ECHO Creating Traffic_Violation environment with Python 3.9...
call conda create -n Traffic_Violation python=3.9 -y
if %ERRORLEVEL% neq 0 (
    ECHO Failed to create environment. Check Conda installation.
    pause
    exit /b %ERRORLEVEL%
)

:: Activate the environment
ECHO Activating Traffic_Violation environment...
call conda activate Traffic_Violation
if %ERRORLEVEL% neq 0 (
    ECHO Failed to activate environment.
    pause
    exit /b %ERRORLEVEL%
)

:: Install conda-forge dependencies
ECHO Installing conda-forge dependencies...
call conda install -c conda-forge numpy=1.26.4 scikit-learn=1.5.2 scikit-image=0.24.0 scipy=1.13.1 -y
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install conda-forge dependencies.
    pause
    exit /b %ERRORLEVEL%
)

:: Install PyTorch and torchvision with CUDA 11.8
ECHO Installing PyTorch and torchvision with CUDA 11.8...
call conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia -y
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install PyTorch/torchvision.
    pause
    exit /b %ERRORLEVEL%
)

:: Install pip dependencies
ECHO Installing pip dependencies...
pip install requests==2.32.3 tqdm==4.66.5 packaging==24.1 importlib_metadata==8.4.0
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install pip dependencies (part 1).
    pause
    exit /b %ERRORLEVEL%
)

pip install seaborn==0.13.2 pandas==2.2.3 matplotlib==3.9.2 wget==3.2
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install pip dependencies (part 2).
    pause
    exit /b %ERRORLEVEL%
)

pip install opencv-python-headless==4.10.0.84 --no-deps
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install opencv-python-headless.
    pause
    exit /b %ERRORLEVEL%
)

pip install deep-sort-realtime==1.3.2 shapely==2.0.6
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install deep-sort-realtime and shapely.
    pause
    exit /b %ERRORLEVEL%
)

pip install sahi==0.11.18 --no-deps
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install sahi.
    pause
    exit /b %ERRORLEVEL%
)

pip install ikomia==0.11.1 --no-deps
if %ERRORLEVEL% neq 0 (
    ECHO Failed to install ikomia.
    pause
    exit /b %ERRORLEVEL%
)

ECHO Environment setup complete! Run 'conda activate Traffic_Violation' to use it.
pause