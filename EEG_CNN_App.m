classdef EEG_CNN_App < matlab.apps.AppBase
    % Properti publik untuk UI
    properties (Access = public)
        UIFigure                      matlab.ui.Figure
        ComputingTimePanel            matlab.ui.container.Panel
        CoumputeTime                  matlab.ui.control.EditField 
        JenisEmosiPanel               matlab.ui.container.Panel
        Description                   matlab.ui.control.TextArea
        Diagnose                      matlab.ui.control.EditField
        ProsesdanPrediksiEmosiButton  matlab.ui.control.Button
        ResetButton                   matlab.ui.control.Button
        BrowseFile                    matlab.ui.control.EditField
        SelectDataEditFieldLabel      matlab.ui.control.Label
        BrowseButton                  matlab.ui.control.Button
        Judul                         matlab.ui.control.Label
        EEGSIGNALPanel                matlab.ui.container.Panel
        GraphRaw                      matlab.ui.control.UIAxes % Sinyal Mentah
        Graph                         matlab.ui.control.UIAxes % Sinyal Bersih
    end
    
    % Properti privat untuk Model dan Parameter
    properties (Access = private)
        net             
        bpFilt          
        Fs_new          
        WINDOW_SAMPLES  
        STEP_SAMPLES    
        POOR_SIGNAL_THRESHOLD 
        
        Fs_orig = 512;  
    end
    
    methods (Access = private)
        
        % --- FUNGSI UTAMA APP (Logika) ---
        
        function startupFcn(app)
            try
                modelFile = 'Best_EEG_Model.mat';
                if ~exist(modelFile, 'file')
                    error('File %s tidak ditemukan.', modelFile);
                end
                
                modelData = load(modelFile);
                app.net = modelData.net;
                app.bpFilt = modelData.bpFilt;
                app.Fs_new = modelData.Fs_new;
                app.WINDOW_SAMPLES = modelData.WINDOW_SAMPLES;
                app.STEP_SAMPLES = modelData.STEP_SAMPLES;
                app.POOR_SIGNAL_THRESHOLD = modelData.POOR_SIGNAL_THRESHOLD;
                
                app.Diagnose.Value = 'Sistem Siap.';
                app.Description.Value = 'Silakan pilih file EEG (.csv) untuk memulai prediksi.';
                
            catch ME
                app.Diagnose.Value = 'Error Model!';
                app.Description.Value = sprintf('Gagal memuat model: %s', ME.message);
                uialert(app.UIFigure, app.Description.Value, 'Error Startup');
            end
        end
        
        function BrowseButtonPushed(app, event)
            [file, path] = uigetfile('*.csv', 'Pilih File EEG');
            if isequal(file,0)
                return;
            end
            app.BrowseFile.Value = fullfile(path, file);
        end
        
        function ProsesdanPrediksiEmosiButtonPushed(app, event)
            tic; 
            try
                if isempty(app.BrowseFile.Value)
                    uialert(app.UIFigure, 'Pilih file CSV dulu!', 'Info');
                    return;
                end
                
                if isempty(app.net)
                    uialert(app.UIFigure, 'Model belum dimuat. Cek error startup!', 'Error');
                    return;
                end
                
                app.Diagnose.Value = 'Sedang Memproses...';
                app.Description.Value = 'Membaca sinyal...';
                drawnow;

                % --- BACA DATA ---
                T = readtable(app.BrowseFile.Value);
                if ~ismember('eegRawValueVolts', T.Properties.VariableNames)
                    error('Kolom eegRawValueVolts tidak ditemukan di CSV.');
                end
                RawEEG = T.eegRawValueVolts;
                
                % --- PLOT MENTAH ---
                app.plotRawSignal(RawEEG); 
                app.Description.Value = 'Filtering, Resampling, dan Klasifikasi...';
                drawnow;

                % --- JALANKAN PREDIKSI ---
                [final_pred, sample_signal] = app.runPrediction(T); 
            
                % Tampilkan Hasil
                app.Diagnose.Value = char(final_pred);
                
                if final_pred == "Normal"
                    app.Description.Value = "Terdeteksi kondisi emosi stabil/netral.";
                    app.Diagnose.FontColor = [0 0.5 0]; 
                elseif final_pred == "Takut"
                    app.Description.Value = "Terdeteksi indikasi rasa takut/cemas pada sinyal.";
                    app.Diagnose.FontColor = [0.8 0 0]; 
                else
                    app.Description.Value = "Tidak dapat menentukan kelas.";
                    app.Diagnose.FontColor = 'black';
                end
                
                % --- PLOT BERSIH ---
                app.plotCleanSignal(sample_signal);
            
                elapsed = toc;
                app.CoumputeTime.Value = sprintf('%.3f detik', elapsed);
            
            catch ME
                uialert(app.UIFigure, ME.message, 'Error Processing');
                app.Diagnose.Value = 'Gagal';
                app.Description.Value = ME.message;
                app.Diagnose.FontColor = [0.8 0 0]; 
            end
        end
        
        function ResetButtonPushed(app, event)
            app.BrowseFile.Value = '';
            app.Diagnose.Value = '';
            app.Description.Value = '';
            app.CoumputeTime.Value = '';
            app.Diagnose.FontColor = 'black';
            
            % Reset Kedua Grafik
            cla(app.GraphRaw);
            title(app.GraphRaw, 'Sinyal EEG Mentah');
            xlabel(app.GraphRaw, 'Waktu');
            ylabel(app.GraphRaw, 'Amplitudo');
            
            cla(app.Graph);
            title(app.Graph, 'Sinyal EEG Bersih');
            xlabel(app.Graph, 'Waktu');
            ylabel(app.Graph, 'Amplitudo');
        end
        
        % --- FUNGSI PLOT SINYAL MENTAH ---
        function plotRawSignal(app, sig)
            cla(app.GraphRaw);
            t = (0:length(sig)-1) / app.Fs_orig; 
            max_time_plot = min(5, max(t));
            idx_limit = min(length(sig), round(max_time_plot * app.Fs_orig));

            plot(app.GraphRaw, t(1:idx_limit), sig(1:idx_limit), 'LineWidth', 0.5, 'Color', [0.8 0 0.2]); 
            grid(app.GraphRaw, 'on');
            title(app.GraphRaw, 'Sinyal EEG Mentah (Raw, 512 Hz)');
            xlabel(app.GraphRaw, 'Waktu (detik)');
            ylabel(app.GraphRaw, 'Amplitudo (V)');
            xlim(app.GraphRaw, [0 max_time_plot]);
            
        end
        
        % --- FUNGSI PLOT SINYAL BERSIH ---
        function plotCleanSignal(app, sig)
            cla(app.Graph);
            t = (0:length(sig)-1) / app.Fs_new;
            
            plot(app.Graph, t, sig, 'LineWidth', 1.5, 'Color', [0 0.4470 0.7410]); 
            grid(app.Graph, 'on');
            title(app.Graph, 'Contoh Sinyal EEG Bersih (Filtered & Windowed, 128 Hz)');
            xlabel(app.Graph, 'Waktu (detik)');
            ylabel(app.Graph, 'Amplitudo (uV)');
            xlim(app.Graph, [0 max(t)]);
        end

        % --- FUNGSI UTAMA PREDIKSI ---
        function [final_prediction, display_signal] = runPrediction(app, T)
            
            if ~ismember('eegRawValueVolts', T.Properties.VariableNames) || ~ismember('poorSignal', T.Properties.VariableNames)
                error('Kolom eegRawValueVolts atau poorSignal tidak ditemukan di CSV.');
            end
            
            RawEEG = T.eegRawValueVolts;
            PoorSignal = T.poorSignal;
            
            ds_ratio = app.Fs_orig / app.Fs_new; 
            min_samples = app.WINDOW_SAMPLES * ds_ratio;
            if length(RawEEG) < min_samples
                 error('Durasi sinyal terlalu pendek.');
            end
            
            % PREPROCESSING 1D 
            RawEEG_new = resample(RawEEG, app.Fs_new, app.Fs_orig);
            PoorSignal_new = PoorSignal(1:ds_ratio:end);
            
            minLength = min(length(RawEEG_new), length(PoorSignal_new));
            FilteredEEG = RawEEG_new(1:minLength);
            PoorSignal_new = PoorSignal_new(1:minLength);

            FilteredEEG = filter(app.bpFilt, FilteredEEG);
            
            X_Batch = cell(0, 1);
            display_signal = [];
            signal_length = length(FilteredEEG);
            
            % Windowing & Sliding
            for start_idx = 1 : app.STEP_SAMPLES : (signal_length - app.WINDOW_SAMPLES)
                end_idx = start_idx + app.WINDOW_SAMPLES - 1;
                
                if any(PoorSignal_new(start_idx:end_idx) > app.POOR_SIGNAL_THRESHOLD)
                    continue; 
                end
                
                win_sig = FilteredEEG(start_idx:end_idx);
                
                % Z-Score Standardization
                if std(win_sig) < 1e-6 
                    continue;
                end
                win_std = (win_sig - mean(win_sig)) / std(win_sig);
                
                X_Batch{end+1} = win_std'; 
                
                display_signal = win_sig; 
            end
            
            if isempty(X_Batch)
                error('Tidak ada jendela sinyal bersih.');
            end
            
            % PREDIKSI BATCH 
            preds = classify(app.net, X_Batch);
            final_prediction = mode(preds);
        end
    end
    
    % --- INISIALISASI KOMPONEN UI (Diperbaiki Layout) ---
    methods (Access = private)
        function createComponents(app)
            % Create UIFigure
            app.UIFigure = uifigure('Visible', 'off');
            app.UIFigure.Position = [100 100 640 540]; % Disesuaikan
            app.UIFigure.Name = 'EEG Emotion Detector';
            
            % Create Judul (Header)
            app.Judul = uilabel(app.UIFigure);
            app.Judul.HorizontalAlignment = 'center';
            app.Judul.FontSize = 18;
            app.Judul.FontWeight = 'bold';
            app.Judul.Position = [42 470 557 47];
            app.Judul.Text = {'DETEKSI RASA TAKUT BERBASIS EEG'; 'MENGGUNAKAN 1D-CNN-LSTM'};

            % Select Data Area
            app.SelectDataEditFieldLabel = uilabel(app.UIFigure);
            app.SelectDataEditFieldLabel.HorizontalAlignment = 'center';
            app.SelectDataEditFieldLabel.Position = [28 440 70 22];
            app.SelectDataEditFieldLabel.Text = 'Pilih File';
            
            app.BrowseFile = uieditfield(app.UIFigure, 'text');
            app.BrowseFile.Position = [100 440 300 22]; % Posisi disesuaikan
            
            app.BrowseButton = uibutton(app.UIFigure, 'push');
            app.BrowseButton.ButtonPushedFcn = createCallbackFcn(app, @BrowseButtonPushed, true);
            app.BrowseButton.Position = [410 440 72 22]; % Posisi disesuaikan
            
            % Create EEGSIGNALPanel
            app.EEGSIGNALPanel = uipanel(app.UIFigure);
            app.EEGSIGNALPanel.TitlePosition = 'centertop';
            app.EEGSIGNALPanel.Title = 'VISUALISASI SINYAL';
            app.EEGSIGNALPanel.FontWeight = 'bold';
            app.EEGSIGNALPanel.Position = [28 200 586 230]; % Disesuaikan untuk 2 plot
            
            % Create GraphRaw (SINYAL MENTAH - ATAS)
            app.GraphRaw = uiaxes(app.EEGSIGNALPanel);
            title(app.GraphRaw, 'Sinyal EEG Mentah')
            xlabel(app.GraphRaw, 'Waktu')
            ylabel(app.GraphRaw, 'Amplitudo (V)')
            app.GraphRaw.Position = [20 125 545 75]; % Posisi atas
            
            % Create Graph (SINYAL BERSIH - BAWAH)
            app.Graph = uiaxes(app.EEGSIGNALPanel);
            title(app.Graph, 'Contoh Sinyal EEG Bersih')
            xlabel(app.Graph, 'Waktu')
            ylabel(app.Graph, 'Amplitudo (uV)')
            app.Graph.Position = [20 25 545 75]; % Posisi bawah

            % Create JenisEmosiPanel
            app.JenisEmosiPanel = uipanel(app.UIFigure);
            app.JenisEmosiPanel.TitlePosition = 'centertop';
            app.JenisEmosiPanel.Title = 'Hasil Diagnosa';
            app.JenisEmosiPanel.FontWeight = 'bold';
            app.JenisEmosiPanel.Position = [28 40 308 141]; % Disesuaikan lebih ke bawah
            
            % Create Diagnose
            app.Diagnose = uieditfield(app.JenisEmosiPanel, 'text');
            app.Diagnose.Editable = 'off';
            app.Diagnose.Position = [19 87 272 24];
            app.Diagnose.FontSize = 14;
            app.Diagnose.FontWeight = 'bold';
            app.Diagnose.HorizontalAlignment = 'center';
            
            % Create Description
            app.Description = uitextarea(app.JenisEmosiPanel);
            app.Description.Editable = 'off';
            app.Description.Position = [19 14 272 60];
            
            % Create ComputingTimePanel
            app.ComputingTimePanel = uipanel(app.UIFigure);
            app.ComputingTimePanel.TitlePosition = 'centertop';
            app.ComputingTimePanel.Title = 'Waktu Komputasi';
            app.ComputingTimePanel.FontWeight = 'bold';
            app.ComputingTimePanel.Position = [363 115 252 67]; % Disesuaikan
            
            % Create CoumputeTime
            app.CoumputeTime = uieditfield(app.ComputingTimePanel, 'text');
            app.CoumputeTime.Editable = 'off';
            app.CoumputeTime.Position = [55 15 143 22];
            app.CoumputeTime.HorizontalAlignment = 'center';

            % Create ProsesButton
            app.ProsesdanPrediksiEmosiButton = uibutton(app.UIFigure, 'push');
            app.ProsesdanPrediksiEmosiButton.ButtonPushedFcn = createCallbackFcn(app, @ProsesdanPrediksiEmosiButtonPushed, true);
            app.ProsesdanPrediksiEmosiButton.Position = [370 50 110 40]; % Disesuaikan
            app.ProsesdanPrediksiEmosiButton.Text = {'Proses &'; 'Prediksi'};
            app.ProsesdanPrediksiEmosiButton.FontWeight = 'bold';
            app.ProsesdanPrediksiEmosiButton.BackgroundColor = [0.30 0.75 0.93];

            % Create ResetButton
            app.ResetButton = uibutton(app.UIFigure, 'push');
            app.ResetButton.ButtonPushedFcn = createCallbackFcn(app, @ResetButtonPushed, true);
            app.ResetButton.Position = [490 50 110 40]; % Disesuaikan
            app.ResetButton.Text = 'Reset';
            
            app.UIFigure.Visible = 'on';
        end
    end
    
    % App creation and deletion
    methods (Access = public)
        function app = EEG_CNN_App() 
            createComponents(app)
            startupFcn(app)
            
            if nargout == 0
                clear app
            end
        end
        function delete(app)
            delete(app.UIFigure)
        end
    end
end