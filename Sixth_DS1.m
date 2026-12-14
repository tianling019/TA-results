
%% ============================================================
% DS1 BATCH 1
% 5-FOLD TRAIN / VALIDATION / TEST
% LBP + RBF-SVM
%
% TOTAL:
%   5 independent SVM models
%   55 validation WSIs
%   66 test WSIs
%   121 WSI prediction sets
%   242 classification map files
%
% Training WSIs: Used for training only.
% Validation WSIs: Generate maps only.
% Test WSIs: Generate maps only.
%
% Each WSI is predicted using the model from the fold
% in which that WSI belongs to the test or validation set.
%% ============================================================

clear;
close all;
clc;

tic;

%% 1. SETTINGS

FeatureSelection = 3;  % LBP

K_fold = 5;

OutputFolder = 'DS1_5Fold_LBP_SVM_Results';

if ~exist(OutputFolder,'dir')
    mkdir(OutputFolder);
end

%% 2. LOAD DATA

load('text.mat');

FileNameList = text(:,1);

Labels = string(text(:,2));

CatLabel = zeros(length(Labels),1);

CatLabel(Labels == "Tumor") = 1;
CatLabel(Labels == "Normal") = 0;

if any(~ismember(Labels,["Tumor","Normal"]))
    error('Unknown class label detected.');
end

% Load LBP features
Data3 = readmatrix('LBP.xlsx','Sheet',1);

DataArrayLength = length(FileNameList);

if size(Data3,1) ~= DataArrayLength
    error('LBP rows do not match number of patches.');
end

if any(~isfinite(Data3(:)))
    error('LBP feature matrix contains NaN or Inf.');
end

fprintf('Total patches: %d\n',DataArrayLength);
fprintf('LBP features: %d\n',size(Data3,2));

%% 3. DEFINE DS1 FOLDS
%
% Column 1 = TEST
% Column 2 = VALIDATION
% Column 3 = TRAIN
%
% Underscore suffix ignored.

folds = cell(5,3);

% ================= FOLD 1 =================

folds{1,1} = [4 5 8 11 13 14 15 20 24 29 35 38 54 60];

folds{1,2} = [9 17 25 30 46 48 51 53 58 66 67];

folds{1,3} = [2 3 6 7 10 12 16 19 21 22 23 26 27 28 ...
              31 32 33 34 36 37 40 42 43 44 45 47 49 ...
              50 52 55 56 57 59 61 62 63 64 65 68 69 70];

% ================= FOLD 2 =================

folds{2,1} = [9 12 27 28 31 45 46 47 49 51 58 62 63 68];

folds{2,2} = [3 19 26 33 40 44 48 50 52 55 69];

folds{2,3} = [2 4 5 6 7 8 10 11 13 14 15 16 17 20 ...
              21 22 23 24 25 29 30 32 34 35 36 37 38 ...
              42 43 53 54 56 57 59 60 61 64 65 66 67 70];

% ================= FOLD 3 =================

folds{3,1} = [3 7 22 25 32 33 34 37 40 42 50 57 67];

folds{3,2} = [2 9 10 28 46 48 49 51 58 64 68];

folds{3,3} = [4 5 6 8 11 12 13 14 15 16 17 19 20 21 ...
              23 24 26 27 29 30 31 35 36 38 43 44 45 ...
              47 52 53 54 55 56 59 60 61 62 63 65 66 69 70];

% ================= FOLD 4 =================

folds{4,1} = [2 16 21 26 30 43 52 53 56 61 64 66 70];

folds{4,2} = [6 7 14 22 29 32 37 42 55 57 65];

folds{4,3} = [3 4 5 8 9 10 11 12 13 15 17 19 20 23 ...
              24 25 27 28 31 33 34 35 36 38 40 44 45 ...
              46 47 48 49 50 51 54 58 59 60 62 63 67 68 69];

% ================= FOLD 5 =================

folds{5,1} = [6 10 17 19 23 36 44 48 55 59 65 69];

folds{5,2} = [8 12 22 32 34 49 50 51 57 61 67];

folds{5,3} = [2 3 4 5 7 9 11 13 14 15 16 20 21 24 ...
              25 26 27 28 29 30 31 33 35 37 38 40 ...
              42 43 45 46 47 52 53 54 56 58 60 62 ...
              63 64 66 68 70];

%% 4. CHECK SAMPLE ASSIGNMENTS
% Get all 66 WSI IDs from the first fold
SampleID = unique([folds{1,1}, folds{1,2}, folds{1,3}]);

SampleSize = length(SampleID);

fprintf('Total DS1 WSIs: %d\n',SampleSize);

for f = 1:K_fold

    TestID = folds{f,1};
    ValID = folds{f,2};
    TrainID = folds{f,3};

    if ~isempty(intersect(TestID,ValID)) || ...
       ~isempty(intersect(TestID,TrainID)) || ...
       ~isempty(intersect(ValID,TrainID))

        error('Overlapping WSIs in Fold %d.',f);
    end

    AllIDs = [TestID ValID TrainID];

    if ~isequal(sort(AllIDs),sort(SampleID))
        error('Incomplete sample assignment in Fold %d.',f);
    end

end

%% 5. EXTRACT PATCH SAMPLE IDs

PatchSampleID = zeros(DataArrayLength,1);

for i = 1:DataArrayLength

    PatchSampleID(i) = ExtractSampleID(FileNameList(i));

end

if any(~ismember(PatchSampleID,SampleID))
    error('Some patch sample IDs are not in DS1 fold assignments.');
end

%% 6. TRACK OUTPUTS

AllTestSamples = [];
AllValSamples = [];

%% 7. FIVE-FOLD EXPERIMENT

for iterFold = 1:K_fold

    fprintf('\n');
    fprintf('========================================\n');
    fprintf('             FOLD %d\n',iterFold);
    fprintf('========================================\n');

    %% 7.1 SAMPLE ASSIGNMENT

    TestSampleID = folds{iterFold,1};

    ValSampleID = folds{iterFold,2};

    TrainSampleID = folds{iterFold,3};

    fprintf('Training WSIs: %d\n',length(TrainSampleID));
    fprintf('Validation WSIs: %d\n',length(ValSampleID));
    fprintf('Testing WSIs: %d\n',length(TestSampleID));

    %% 7.2 PATCH ASSIGNMENT

    TrainLabel = ismember(PatchSampleID,TrainSampleID);

    ValLabel = ismember(PatchSampleID,ValSampleID);

    TestLabel = ismember(PatchSampleID,TestSampleID);

    fprintf('Training patches: %d\n',sum(TrainLabel));
    fprintf('Validation patches: %d\n',sum(ValLabel));
    fprintf('Testing patches: %d\n',sum(TestLabel));

    %% 7.3 CHECK TRAINING CLASSES

    if length(unique(CatLabel(TrainLabel))) ~= 2
        error('Both classes are not available in Fold %d training.',iterFold);
    end

    %% 7.4 FEATURE SCALING
    % Training patches only.

    ScalingParameterMin = min(Data3(TrainLabel,:),[],1);

    ScalingParameterMax = max(Data3(TrainLabel,:),[],1);

    ScalingRange = ScalingParameterMax - ScalingParameterMin;

    ScalingRange(ScalingRange == 0) = 1;

    Data = (Data3 - ScalingParameterMin) ./ ScalingRange;

    %% 7.5 TRAIN SVM

    fprintf('\nTraining SVM Fold %d...\n',iterFold);

    PatchClassifier = fitcsvm( ...
        Data(TrainLabel,:), ...
        CatLabel(TrainLabel), ...
        'KernelFunction','rbf', ...
        'BoxConstraint',5);

    %% 7.6 POSTERIOR CALIBRATION

    ScoreCVSVMModel = fitSVMPosterior(PatchClassifier);

    ClassNames = ScoreCVSVMModel.ClassNames;

    TumorColumn = find(ClassNames == 1,1);

    if isempty(TumorColumn)
        error('Tumor class not found in Fold %d.',iterFold);
    end

    %% 7.7 SAVE FOLD MODEL

    ModelFileName = fullfile(OutputFolder, ...
        sprintf('DS1_SVM_Model_Fold%d.mat',iterFold));

    save(ModelFileName, ...
        'ScoreCVSVMModel', ...
        'ScalingParameterMin', ...
        'ScalingParameterMax', ...
        'ScalingRange', ...
        'TrainSampleID', ...
        'ValSampleID', ...
        'TestSampleID', ...
        'TumorColumn', ...
        'FeatureSelection');

    %% 7.8 VALIDATION MAPS

    fprintf('\nGenerating validation maps...\n');

    GenerateMaps( ...
        ValSampleID, ...
        ScoreCVSVMModel, ...
        ScalingParameterMin, ...
        ScalingRange, ...
        TumorColumn, ...
        OutputFolder, ...
        iterFold, ...
        'Validation');

    %% 7.9 TEST MAPS

    fprintf('\nGenerating test maps...\n');

    GenerateMaps( ...
        TestSampleID, ...
        ScoreCVSVMModel, ...
        ScalingParameterMin, ...
        ScalingRange, ...
        TumorColumn, ...
        OutputFolder, ...
        iterFold, ...
        'Test');

    %% 7.10 TRACK COMPLETED SAMPLES

    AllTestSamples = [AllTestSamples TestSampleID];

    AllValSamples = [AllValSamples ValSampleID];

    fprintf('\nFold %d completed.\n',iterFold);

end

%% 8. FINAL CHECKS

fprintf('\n');
fprintf('========================================\n');
fprintf('         FINAL DS1 RESULTS\n');
fprintf('========================================\n');

fprintf('Total test assignments: %d\n',length(AllTestSamples));

fprintf('Unique test WSIs: %d\n',length(unique(AllTestSamples)));

fprintf('Total validation assignments: %d\n',length(AllValSamples));

fprintf('Unique validation WSIs: %d\n',length(unique(AllValSamples)));

% Check total assignments
assert(length(AllTestSamples) == 66, ...
    'Expected 66 test assignments.');

assert(length(AllValSamples) == 55, ...
    'Expected 55 validation assignments.');

% Check unique test WSIs
assert(length(unique(AllTestSamples)) == 66, ...
    'Unexpected repeated test WSIs.');

% Validation WSIs can repeat across folds
assert(length(unique(AllValSamples)) <= 55, ...
    'Invalid validation WSI count.');

% Check test and validation are disjoint within each fold
for f = 1:K_fold

    assert(isempty(intersect(folds{f,1},folds{f,2})), ...
        'Test/validation overlap in Fold %d.',f);

end

fprintf('\nSUCCESS: 66 test and 55 validation assignments processed.\n');

fprintf('Total WSI prediction assignments: %d\n', ...
    length(AllTestSamples)+length(AllValSamples));

toc;


%% ============================================================
% FUNCTION 1: EXTRACT SAMPLE ID
%% ============================================================

function outputSampleID = ExtractSampleID(cellFileName)

    if iscell(cellFileName)
        strFileName = char(string(cellFileName{1}));
    else
        strFileName = char(string(cellFileName));
    end

    % Accept:
    % S4_4_patch.tif
    % 4_4_patch.tif
    % S4.tif

    tokens = regexp(strFileName, ...
        '^S?(\d+)(?:_|\.|$)', ...
        'tokens','once');

    if isempty(tokens)
        error('Cannot extract WSI ID from: %s',strFileName);
    end

    outputSampleID = str2double(tokens{1});

end


%% ============================================================
% FUNCTION 2: GENERATE VALIDATION / TEST MAPS
%% ============================================================

function GenerateMaps( ...
    SampleIDs, ...
    ScoreCVSVMModel, ...
    ScalingParameterMin, ...
    ScalingRange, ...
    TumorColumn, ...
    OutputFolder, ...
    iterFold, ...
    PartitionName)

    for iterSample = 1:length(SampleIDs)

        SAMPLE_ID = SampleIDs(iterSample);

        fprintf('%s WSI %d\n',PartitionName,SAMPLE_ID);

        %% LOAD GRID

        SampleFileName = sprintf('S%d.mat',SAMPLE_ID);

        if ~isfile(SampleFileName)
            error('Missing file: %s',SampleFileName);
        end

        GridData = load(SampleFileName,'PatchGrids');

        if ~isfield(GridData,'PatchGrids')
            error('PatchGrids missing from %s',SampleFileName);
        end

        CurrentImageGrids = GridData.PatchGrids;

        [Size_Y,Size_X] = size(CurrentImageGrids);

        %% LOAD LBP

        LBPFileName = sprintf('LBP%d.mat',SAMPLE_ID);

        if ~isfile(LBPFileName)
            error('Missing file: %s',LBPFileName);
        end

        LBPData = load(LBPFileName,'LBP_Vector');

        if ~isfield(LBPData,'LBP_Vector')
            error('LBP_Vector missing from %s',LBPFileName);
        end

        LBP_Vector = LBPData.LBP_Vector;

        if size(LBP_Vector,1) ~= Size_Y || ...
           size(LBP_Vector,2) ~= Size_X

            error('LBP and PatchGrids dimensions differ for WSI %d.',SAMPLE_ID);
        end

        %% INITIALIZE MAPS

        PatchPrediction = zeros(Size_Y,Size_X);

        PatchScore = zeros(Size_Y,Size_X);

        %% FIND VALID PATCHES

        ActiveIndices = find(CurrentImageGrids == 1);

        NumberOfPatches = length(ActiveIndices);

        if NumberOfPatches == 0
            warning('No active patches in WSI %d.',SAMPLE_ID);
            continue;
        end

        %% EXTRACT FEATURES

        NumberOfFeatures = size(LBP_Vector,3);

        SinglePatchFeatures = zeros( ...
            NumberOfPatches,NumberOfFeatures);

        for p = 1:NumberOfPatches

            [iterY,iterX] = ind2sub( ...
                [Size_Y,Size_X],ActiveIndices(p));

            SinglePatchFeatures(p,:) = reshape( ...
                LBP_Vector(iterY,iterX,:),1,[]);

        end

        %% FEATURE SCALING

        SinglePatchFeatures = ...
            (SinglePatchFeatures - ScalingParameterMin) ...
            ./ ScalingRange;

        %% PREDICTION

        [PredictedClass,Score] = predict( ...
            ScoreCVSVMModel,SinglePatchFeatures);

        %% GENERATE MAPS

        PatchPrediction(ActiveIndices) = PredictedClass;

        PatchScore(ActiveIndices) = Score(:,TumorColumn);

        %% SAVE DECISION MAP

        DecisionMapFileName = fullfile(OutputFolder, ...
            sprintf('DS1_%s_Decision_Fold%d_Sample%d.mat', ...
            PartitionName,iterFold,SAMPLE_ID));

        save(DecisionMapFileName,'PatchPrediction');

        %% SAVE PROBABILITY MAP

        ProbabilityMapFileName = fullfile(OutputFolder, ...
            sprintf('DS1_%s_Probability_Fold%d_Sample%d.mat', ...
            PartitionName,iterFold,SAMPLE_ID));

        save(ProbabilityMapFileName,'PatchScore');

    end

end
