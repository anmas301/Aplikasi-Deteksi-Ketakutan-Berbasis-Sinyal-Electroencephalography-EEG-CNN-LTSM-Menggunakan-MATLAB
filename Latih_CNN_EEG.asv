clc;
clear;
close all;
addpath('TrainingData');

fprintf('Menyiapkan parameter...\n');

Fs_orig = 512; 
POOR_SIGNAL_THRESHOLD = 10;

Fs_new = 128;
F_pass = [4 45]; 

WINDOW_SECONDS = 2;
WINDOW_SAMPLES = Fs_new * WINDOW_SECONDS; 
STEP_SECONDS = 0.5;
STEP_SAMPLES = Fs_new * STEP_SECONDS; 

bpFilt = designfilt('bandpassiir', ...
    'FilterOrder', 8, ...
    'PassbandFrequency1', F_pass(1), ...
    'PassbandFrequency2', F_pass(2), ...
    'SampleRate', Fs_new);

fprintf('Membaca daftar file...\n');
NormalFiles = dir(fullfile('TrainingData', 'Normal_*.csv'));
TakutFiles = dir(fullfile('TrainingData', 'Takut_*.csv'));
AllFiles = [NormalFiles; TakutFiles];
numFiles = length(AllFiles);
FileLabels = strings(numFiles, 1);

for i = 1:numFiles
    if contains(AllFiles(i).name, 'Normal', 'IgnoreCase', true)
        FileLabels(i) = "Normal";
    else
        FileLabels(i) = "Takut";
    end
end
FileLabelsCat = categorical(FileLabels);
ClassNames = categories(FileLabelsCat);
numClasses = length(ClassNames);


counts = groupcounts(FileLabelsCat);
K_FOLDS = min(counts);

if K_FOLDS < 2
    error('Tidak cukup data untuk cross-validation. Minimal harus ada 2 file per kelas.');
end
if K_FOLDS > 10
    K_FOLDS = 10; 
end

fprintf('Menyiapkan %d-Fold Cross-Validation...\n', K_FOLDS);
cv = cvpartition(FileLabelsCat, 'KFold', K_FOLDS);
allMetrics = cell(cv.NumTestSets, 1);
allConfusionMatrices = cell(cv.NumTestSets, 1); % Pastikan diinisialisasi sebagai cell array

% Variabel untuk menyimpan model terbaik
bestAccuracy = 0;
bestModel = [];
bestFoldIndex = 0;

fprintf('Memulai loop K-Fold...\n');

for k = 1:cv.NumTestSets
    fprintf('\n========================================\n');
    fprintf('Fold %d/%d\n', k, cv.NumTestSets);
    fprintf('========================================\n');

    idxTrainFiles = training(cv, k);
    idxValFiles = test(cv, k);
    TrainFiles = AllFiles(idxTrainFiles);
    ValFiles = AllFiles(idxValFiles);
    ValLabels_Truth = FileLabelsCat(idxValFiles);

    % --- PROSES DATA TRAINING ---
    fprintf('--- Memproses Data Training (Fold %d) ---\n', k);
    [X_Train_Cell, Y_Train] = processFilesToWindows(TrainFiles, Fs_orig, Fs_new, bpFilt, ...
        POOR_SIGNAL_THRESHOLD, WINDOW_SAMPLES, STEP_SAMPLES);
    
    if isempty(X_Train_Cell)
        warning('Fold %d: Tidak ada data training valid. Skip.', k);
        allConfusionMatrices{k} = zeros(numClasses, numClasses);
        allMetrics{k} = struct('Accuracy', 0, 'Precision', zeros(1, numClasses), 'Recall', zeros(1, numClasses), 'F1', zeros(1, numClasses));
        continue;
    end
    
    % Oversampling
    [X_Train, Y_Train] = oversampleData(X_Train_Cell, Y_Train);
    
    % --- DEFINISI MODEL ---
    numFeatures = 1;
    layers = [
        sequenceInputLayer(numFeatures, 'Name', 'input', 'MinLength', WINDOW_SAMPLES)
        
        convolution1dLayer(5, 32, 'Padding', 'causal', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool1')
        
        convolution1dLayer(5, 64, 'Padding', 'causal', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool2')
        
        lstmLayer(100, 'OutputMode', 'last', 'Name', 'lstm')
        fullyConnectedLayer(numClasses, 'Name', 'fc')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'output')
    ];
    
    options = trainingOptions('adam', ...
        'MaxEpochs', 20, ...
        'MiniBatchSize', 32, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false, ...
        'Plots', 'none'); 
    
    fprintf('Melatih Model (Fold %d)...\n', k);
    net_current = trainNetwork(X_Train, Y_Train, layers, options);

    % --- VALIDASI ---
    fprintf('Validasi (Fold %d)...\n', k);
    numValFiles = length(ValFiles);
    allTrueLabels_Fold = categorical([]);
    allPredLabels_Fold = categorical([]);

    for i = 1:numValFiles
        currentFile = ValFiles(i);
        trueLabel = ValLabels_Truth(i);
        
        [X_File_Windows, ~] = processFilesToWindows(currentFile, Fs_orig, Fs_new, bpFilt, ...
            POOR_SIGNAL_THRESHOLD, WINDOW_SAMPLES, STEP_SAMPLES);
        
        if isempty(X_File_Windows)
            continue;
        end
        
        Y_Pred_Windows = classify(net_current, X_File_Windows);
        filePrediction = mode(Y_Pred_Windows);
        
        allTrueLabels_Fold = [allTrueLabels_Fold; trueLabel];
        allPredLabels_Fold = [allPredLabels_Fold; filePrediction];
    end
    
    if ~isempty(allTrueLabels_Fold)
        cm_fold = confusionmat(allTrueLabels_Fold, allPredLabels_Fold, 'Order', ClassNames);
        allConfusionMatrices{k} = cm_fold;
        metrics = evaluateMetrics(cm_fold);
        allMetrics{k} = metrics;
        
        currentAcc = metrics.Accuracy * 100;
        fprintf('Akurasi Fold %d: %.2f%%\n', k, currentAcc);
        
        % SIMPAN JIKA INI MODEL TERBAIK
        if currentAcc > bestAccuracy
            bestAccuracy = currentAcc;
            bestModel = net_current;
            bestFoldIndex = k;
            fprintf('--> Model Baru Terbaik Ditemukan! (%.2f%%)\n', bestAccuracy);
        end
    else
        % Inisialisasi jika tidak ada data valid
        allConfusionMatrices{k} = zeros(numClasses, numClasses);
        allMetrics{k} = struct('Accuracy', 0, 'Precision', zeros(1, numClasses), 'Recall', zeros(1, numClasses), 'F1', zeros(1, numClasses));
    end
end 


fprintf('\n========================================\n');
fprintf('HASIL CROSS-VALIDASI %d-FOLD SELESAI\n', K_FOLDS);
fprintf('========================================\n');

avgAccuracy = mean(cellfun(@(x) x.Accuracy, allMetrics), 'omitnan');

avgPrecision_macro = mean(cellfun(@(x) mean(x.Precision), allMetrics), 'omitnan');
avgRecall_macro = mean(cellfun(@(x) mean(x.Recall), allMetrics), 'omitnan'); 
avgF1_macro = mean(cellfun(@(x) mean(x.F1), allMetrics), 'omitnan'); 

% Hitung Total CM (Hanya sum dari CM yang berhasil, abaikan CM=0)
validCM = allConfusionMatrices(~cellfun(@(x) all(x(:) == 0), allConfusionMatrices));
if ~isempty(validCM)
    TotalCM = sum(cat(3, validCM{:}), 3);
else
    TotalCM = zeros(numClasses, numClasses);
end


fprintf('Rata-rata Akurasi: %.2f%%\n', avgAccuracy * 100);
fprintf('Rata-rata Precision (Macro): %.2f\n', avgPrecision_macro);
fprintf('Rata-rata Recall (Macro): %.2f\n', avgRecall_macro);
fprintf('Rata-rata F1 (Macro): %.2f\n', avgF1_macro);

% --- PERBAIKAN DISPLAY CM ---
fprintf('Total Confusion Matrix (dari %d Fold):\n', K_FOLDS); 
disp(TotalCM);

figure;
confusionchart(TotalCM, ClassNames);

title(sprintf('Total Confusion Matrix (%d-Fold CV) - Avg. Accuracy: %.2f%%', K_FOLDS, avgAccuracy * 100));


fprintf('\n========================================\n');
if ~isempty(bestModel)
    saveName = 'Best_EEG_Model.mat';
    net = bestModel; 
    
    save(saveName, 'net', 'bpFilt', 'WINDOW_SAMPLES', 'STEP_SAMPLES', ...
         'Fs_new', 'POOR_SIGNAL_THRESHOLD', 'ClassNames');
     
    fprintf('✅ Model Terbaik (dari Fold %d, Akurasi %.2f%%) berhasil disimpan.\n', bestFoldIndex, bestAccuracy);
    fprintf('💾 File: %s\n', saveName);
    fprintf('ℹ️  Gunakan file ini untuk Data Uji dan Aplikasisoaln.\n');
else
    warning('Tidak ada model yang berhasil dilatih.');
end
disp('========================================');
rmpath('TrainingData');


function [X_Windows, Y_Labels] = processFilesToWindows(fileList, Fs_orig, Fs_new, bpFilt, ...
    POOR_SIGNAL_THRESHOLD, WINDOW_SAMPLES, STEP_SAMPLES)
    
    X_Windows = cell(0, 1);
    Y_Labels_List = [];
    ds_ratio = Fs_orig / Fs_new;
    
    for i = 1:length(fileList)
        try
            T = readtable(fullfile(fileList(i).folder, fileList(i).name));
            if ~ismember('eegRawValueVolts', T.Properties.VariableNames), continue; end
            
            RawEEG = T.eegRawValueVolts;
            PoorSig = T.poorSignal;
            
            if length(RawEEG) < (WINDOW_SAMPLES * ds_ratio), continue; end
            
            RawEEG_new = resample(RawEEG, Fs_new, Fs_orig);
            PoorSig_new = PoorSig(1:ds_ratio:end);
            FilteredEEG = filter(bpFilt, RawEEG_new);
            
            if contains(fileList(i).name, 'Normal', 'IgnoreCase', true)
                lbl = "Normal";
            else
                lbl = "Takut";
            end
            
            for start_idx = 1 : STEP_SAMPLES : (length(FilteredEEG) - WINDOW_SAMPLES)
                end_idx = start_idx + WINDOW_SAMPLES - 1;
                
                % Cek kualitas sinyal di jendela (di Fs_new)
                if any(PoorSig_new(start_idx:end_idx) > POOR_SIGNAL_THRESHOLD), continue; end
                
                win_sig = FilteredEEG(start_idx:end_idx);
                % Normalisasi Z-score per jendela
                win_std = (win_sig - mean(win_sig)) / std(win_sig); 
                
                % Data disimpan sebagai baris (1 x WINDOW_SAMPLES)
                X_Windows{end+1} = win_std'; 
                Y_Labels_List = [Y_Labels_List; lbl];
            end
        catch 
            % Jika ada error I/O atau lainnya, skip file
            continue; 
        end
    end
   
    if ~isempty(Y_Labels_List)
        Y_Labels = categorical(Y_Labels_List);
    else
        Y_Labels = categorical([]);
    end
end

function [X_out, Y_out] = oversampleData(X_in, Y_in)
    if isrow(X_in), X_in = X_in'; end
    if isrow(Y_in), Y_in = Y_in'; end
    
    [counts, classes] = groupcounts(Y_in);
    maxCount = max(counts);
    X_out = X_in; Y_out = Y_in;
    
    for i = 1:length(classes)
        currClass = classes(i);
        if counts(i) < maxCount
            numToSample = maxCount - counts(i);
            idx = find(Y_in == currClass);
            % Oversampling dengan replacement=true
            idxRand = randsample(idx, numToSample, true); 
            X_out = [X_out; X_in(idxRand)];
            Y_out = [Y_out; Y_in(idxRand)];
        end
    end
    
    % Acak data hasil oversampling
    rand_idx = randperm(length(Y_out));
    X_out = X_out(rand_idx);
    Y_out = Y_out(rand_idx);
end

function metrics = evaluateMetrics(cm)
    numClasses = size(cm, 1);
    
    metrics.Accuracy = sum(diag(cm)) / sum(cm, 'all');
    
    metrics.Precision = zeros(1, numClasses);
    metrics.Recall = zeros(1, numClasses);
    metrics.F1 = zeros(1, numClasses);
    
    for i = 1:numClasses
        TP = cm(i, i);
        FP = sum(cm(:, i)) - TP;
        FN = sum(cm(i, :)) - TP;
        
        metrics.Precision(i) = TP / (TP + FP);
        metrics.Recall(i) = TP / (TP + FN);
        
        denominatorF1 = (metrics.Precision(i) + metrics.Recall(i));
        metrics.F1(i) = 2 * (metrics.Precision(i) * metrics.Recall(i)) / denominatorF1;
        
        if isnan(metrics.Precision(i)) || isinf(metrics.Precision(i)), metrics.Precision(i) = 0; end
        if isnan(metrics.Recall(i)) || isinf(metrics.Recall(i)), metrics.Recall(i) = 0; end
        if isnan(metrics.F1(i)) || isinf(metrics.F1(i)), metrics.F1(i) = 0; end
    end
end