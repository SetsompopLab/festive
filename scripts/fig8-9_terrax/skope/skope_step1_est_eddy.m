clear all; clc; close all;
addpath(genpath('/path/to/UndoECC/siemens/mex/function'));

% from sGRADSPEC in header file
% CoeffsX.Amp = [-0.00621936982498 0.0212028007954 0.0197845008224];
% CoeffsX.Tau = [0.375589996576 0.222056999803 0.000999980024062];
% CoeffsY.Amp = [-0.0037684799172 -0.0148424999788 0.0935864001513];
% CoeffsY.Tau = [1.99872994423 0.142520993948 0.000330660986947];
% CoeffsZ.Amp = [-0.00254127010703 0.101103000343 0.711826980114];
% CoeffsZ.Tau = [0.168878003955 0.125806003809 0.000281423010165];

CoeffsX.Amp = [0.0132056055591, 0.022406226024, -0.00757951708511];
CoeffsX.Tau = [0.107160069048, 0.00123560416978, 0.000825959607027];
CoeffsY.Amp = [-0.0347743034363, 0.0195920653641, 0.140130132437];
CoeffsY.Tau = [0.106952950358,  0.0663130879402, 0.000217821478145];
CoeffsZ.Amp = [0.0981588885188, 0.00436020130292, 0.722597062588];
CoeffsZ.Tau = [0.128986611962, 0.00568846520036, 0.000278883147985];

dataRoot = '/not/listed/';

%% DSV data - data must be called GRX.dsv, GRY.dsv, etc
dsvFolder = fullfile(dataRoot, 'DSV', 'ID6');
doInterpToRX = true;
[~, ~, ~, ~, gx, gy, gz] = SeqSim_mex(dsvFolder, 'gradient', doInterpToRX);
[time, ~] = getDSV(fullfile(dsvFolder, 'GRZ.dsv'), inf);
doInterpToRX = true;
[RXSamples, RXTime, TXTime, ~, ecc_phase] = SeqSim_mex(dsvFolder, 'eddyPhase', doInterpToRX, CoeffsX, CoeffsY, CoeffsZ);
ecc_phase = reshape(ecc_phase, RXSamples(end), []);
save_path = fullfile(dataRoot, 'proc', 'ID6_eddy_phase.mat');
save(save_path, 'gx', 'gy', 'gz', 'time', 'RXTime', 'RXSamples', 'TXTime', 'ecc_phase');