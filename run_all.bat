@echo off

set BIOSTAMP_ZIP=D:\FullDataSet_PD-BioStampRC21.zip

cd /d "%~dp0"
if not exist logs mkdir logs
echo PADS v2 run started %date% %time% > logs\_progress.txt

call :run step2_features            step2_features.py
call :run step2b_clinical_features  step2b_clinical_features.py
call :run step3_labels              step3_labels.py
call :run a0_cv_artifact            a0_cv_artifact.py
call :run a1_pddd                   a1_main_eval.py "PD vs DD"
call :run a1_pdhc                   a1_main_eval.py "PD vs HC"
call :run a2_device                 a2_device.py
call :run a2b_device_controls       a2b_device_controls.py
call :run a2c_protocol_probe        a2c_protocol_probe.py
call :run a3_differential           a3_differential.py
call :run a4_pd_vs_dd               a4_importance.py pd_vs_dd
call :run a4_pd_vs_hc               a4_importance.py pd_vs_hc
call :run a4_subtype                a4_importance.py subtype
call :run a4b_protocol_families     a4b_protocol_families.py
call :run a5_models                 a5_models_learning.py models
call :run a5_learning               a5_models_learning.py learning
call :run a6_pddd_signal            a6_permutation.py "PD vs DD" signal 200
call :run a6_pdhc_signal            a6_permutation.py "PD vs HC" signal 200
call :run a6_pddd_questionnaire     a6_permutation.py "PD vs DD" questionnaire 200
call :run a9_tuning                 a9_robustness.py tuning
call :run a9_caliper                a9_robustness.py caliper
call :run a10_subgroups             a10_subgroups.py
call :run a11_simulation            a11_simulation.py
call :run a12_multiplicity          a12_multiplicity.py
call :run b2_biostamp_tasks         b2_biostamp_tasks.py "%BIOSTAMP_ZIP%" results\biostamp_tasks.csv
call :run b3_external_validation    b3_external_validation.py
call :run make_figures              make_figures.py
call :run step7a_build_array        step7a_build_array.py
call :run a8_minirocket             a8_minirocket.py
call :run a7_deep_cnn               a7_deep_cnn.py

echo ALL DONE %date% %time% >> logs\_progress.txt
echo.
echo ALL DONE - see logs\_progress.txt
goto :eof

:run
set NAME=%1
shift
echo [%time%] starting %NAME%
echo [%date% %time%] start %NAME% >> logs\_progress.txt
python %1 %2 %3 %4 > logs\%NAME%.txt 2>&1
if errorlevel 1 (
    echo [%date% %time%] FAILED %NAME% - see logs\%NAME%.txt >> logs\_progress.txt
    echo     FAILED - see logs\%NAME%.txt
) else (
    echo [%date% %time%] done  %NAME% >> logs\_progress.txt
)
goto :eof
