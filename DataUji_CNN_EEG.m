% === 1. MEMUAT MODEL TERBARU ===
modelFile = 'Best_EEG_Model.mat';
fprintf('Memuat model yang sudah dilatih (%s)...\n', modelFile);

if ~exist(modelFile, 'file')
    error('File model %s tidak ditemukan. Pastikan Anda telah menjalankan training dan file berada di folder ini.', modelFile);
end

try
    modelData = load(modelFile);
    net = modelData.net;               % Model 1D-CNN-LSTM
    bpFilt = modelData.bpFilt;         % Filter Bandpass yang disimpan
    WINDOW_SAMPLES = modelData.WINDOW_SAMPLES;
    STEP_SAMPLES = modelData.STEP_SAMPLES;
    Fs_new = modelData.Fs_new;         % 128 Hz
    POOR_SIGNAL_THRESHOLD = modelData.POOR_SIGNAL_THRESHOLD;
    Fs_orig = 512; %Frekuensi sinyal EEG dengan Neurosky
    
catch ME
    error('Gagal memuat variabel dari %s. Error: %s', modelFile, ME.message);
end

fprintf('Model dan parameter preprocessing berhasil dimuat.\n');

% === 2. MEMBACA DATA UJI ===
dataUjiFolder = 'DataUji'; % Pastikan folder ini ada dan berisi file CSV
if ~exist(dataUjiFolder, 'dir')
    error('Folder "%s" tidak ditemukan. Buat folder ini dan masukkan file CSV uji ke dalamnya.', dataUjiFolder);
end

fprintf('Membaca file dari %s...\n', dataUjiFolder);
NormalFiles = dir(fullfile(dataUjiFolder, 'Normal_*.csv'));
TakutFiles = dir(fullfile(dataUjiFolder, 'Takut_*.csv')); 
AllTestFiles = [NormalFiles; TakutFiles];
numTestFiles = length(AllTestFiles);

if numTestFiles == 0
    error('Tidak ada file CSV (Normal_*.csv atau Takut_*.csv) yang ditemukan di folder %s.', dataUjiFolder);
end

fprintf('Ditemukan %d file uji.\n', numTestFiles);

% Variabel untuk menyimpan hasil
allTrueLabels = categorical([]);
allPredLabels = categorical([]);

fprintf('\nMemulai evaluasi...\n');

% === 3. LOOP EVALUASI ===
for i = 1:numTestFiles
    currentFile = AllTestFiles(i);
    filePath = fullfile(currentFile.folder, currentFile.name);
    
    % Tentukan Label Asli dari nama file
    if contains(currentFile.name, 'Normal', 'IgnoreCase', true)
        trueLabel = categorical("Normal");
    else
        trueLabel = categorical("Takut"); 
    end
    
    fprintf('Mengevaluasi file: %s (Asli: %s)\n', currentFile.name, string(trueLabel));
    
    try
        T = readtable(filePath);
        if ~ismember('eegRawValueVolts', T.Properties.VariableNames) || ~ismember('poorSignal', T.Properties.VariableNames)
            warning('   -> File CSV tidak valid (kolom hilang). Melewati.');
            continue;
        end
        
        RawEEG = T.eegRawValueVolts;
        PoorSignal = T.poorSignal;
        
        % Cek durasi sinyal minimal
        ds_ratio = Fs_orig / Fs_new;
        if length(RawEEG) < (WINDOW_SAMPLES * ds_ratio)
             warning('   -> Durasi sinyal terlalu pendek. Melewati.');
             continue;
        end
       
        % 1. Downsampling
        RawEEG_new = resample(RawEEG, Fs_new, Fs_orig);
        PoorSignal_new = PoorSignal(1:ds_ratio:end);
        
        % 2. Filtering (Gunakan bpFilt dari model)
        FilteredEEG = filter(bpFilt, RawEEG_new);
        
        % 3. Windowing & Standardisasi
        X_Test_Batch = cell(0, 1); % Inisialisasi batch untuk file ini
        
        for start_idx = 1 : STEP_SAMPLES : (length(FilteredEEG) - WINDOW_SAMPLES)
            end_idx = start_idx + WINDOW_SAMPLES - 1;
            
            % Cek Poor Signal
            if any(PoorSignal_new(start_idx : end_idx) > POOR_SIGNAL_THRESHOLD)
                continue; 
            end
            
            window_signal = FilteredEEG(start_idx : end_idx);
            
            % 4. Standardisasi (Z-Score)
            window_std = (window_signal - mean(window_signal)) / std(window_signal);
            
            % Simpan ke batch (Format sequenceInputLayer)
            X_Test_Batch{end+1} = window_std'; 
        end
        
        if isempty(X_Test_Batch)
            warning('   -> Tidak ada jendela sinyal yang bersih (Poor Signal tinggi). Melewati.');
            continue;
        end
        
        % --- PREDIKSI ---
        % Prediksi seluruh window sekaligus (Batch Prediction)
        windowPredictions = classify(net, X_Test_Batch);
        
        % Voting (Mode) untuk menentukan label file
        filePrediction = mode(windowPredictions);
       
        % Simpan Hasil
        allTrueLabels = [allTrueLabels; trueLabel];
        allPredLabels = [allPredLabels; filePrediction];
        
        % Log hasil per file
        status = "SALAH";
        if filePrediction == trueLabel
            status = "BENAR";
        end
        fprintf('   -> Prediksi: %s (%s)\n', string(filePrediction), status);
        
    catch ME
        warning('   -> Error memproses file %s: %s', currentFile.name, ME.message);
    end
end

fprintf('\n--- Evaluasi Selesai ---\n');

numFilesSuccessfullyPredicted = length(allPredLabels);

if numFilesSuccessfullyPredicted == 0
    error('Tidak ada file yang berhasil dievaluasi.');
end

% === 4. METRIK & VISUALISASI ===
% Hitung akurasi
correctPredictions = sum(allTrueLabels == allPredLabels);
FinalAccuracy = correctPredictions / numFilesSuccessfullyPredicted;

% Tampilkan Confusion Matrix
figure;
confusionchart(allTrueLabels, allPredLabels);
title(sprintf('Confusion Matrix (Data Uji - %d Files)\nAkurasi: %.2f%%', ...
    numFilesSuccessfullyPredicted, FinalAccuracy * 100));

% Tampilkan hasil akhir
disp('========================================');
disp('✅ Evaluasi pada DataUji Selesai');
fprintf('Akurasi Final: %.2f%% (%d dari %d file)\n', FinalAccuracy * 100, correctPredictions, numFilesSuccessfullyPredicted);
disp('========================================');