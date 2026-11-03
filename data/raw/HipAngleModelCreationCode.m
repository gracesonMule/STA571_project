%% import and sort data
fsr_thresh = 0.18;

zeroTorqueTruth = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\ZeroTorqueHipAngle.csv');
config1Truth = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config1HipAngle.csv');
config2Truth = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config2HipAngle.csv');
config3Truth = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config3HipAngle.csv');
zeroTorqueTruth = table2array(zeroTorqueTruth);
config1Truth = table2array(config1Truth);
config2Truth = table2array(config2Truth);
config3Truth = table2array(config3Truth);

zeroTorqueGait = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\ZeroTorqueGaitOnly.csv');
config1Gait = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config1GaitOnly.csv');
config2Gait = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config2GaitOnly.csv');
config3Gait = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\Config3GaitOnly.csv');

exoData = readtable('C:\Users\conno\OneDrive\Desktop\MocapHipMotorDisconformity\Hip Testing\ConnorHipMotorAngleTrial.csv');

mark_idx = zeros(1, 6);
mark = 0;

for i = 1:size(exoData,1)
    if(exoData.mark(i+1) > exoData.mark(i))
        mark_idx(mark+1) = i + 1;
        mark = mark + 1;
        if(mark >= size(mark_idx))
            break
        end
    end
end

% 
config1Exo = horzcat(exoData.DesiredTorque_R_(mark_idx(1):mark_idx(2)) - exoData.DesiredTorque_R_(3), exoData.Gait_100_R_(mark_idx(1):mark_idx(2)), exoData.MeasuredTorque_R_(mark_idx(1):mark_idx(2)), exoData.epoch(mark_idx(1):mark_idx(2))-exoData.epoch(mark_idx(1)-1:mark_idx(2)-1), exoData.DesiredTorque_L_(mark_idx(1):mark_idx(2)) - exoData.DesiredTorque_L_(3), exoData.Gait_100_L_(mark_idx(1):mark_idx(2)), exoData.MeasuredTorque_L_(mark_idx(1):mark_idx(2)), exoData.epoch(mark_idx(1):mark_idx(2))-exoData.epoch(mark_idx(1)-1:mark_idx(2)-1));
config2Exo = horzcat(exoData.DesiredTorque_R_(mark_idx(3):mark_idx(4)) - exoData.DesiredTorque_R_(3), exoData.Gait_100_R_(mark_idx(3):mark_idx(4)), exoData.MeasuredTorque_R_(mark_idx(3):mark_idx(4)), exoData.epoch(mark_idx(3):mark_idx(4))-exoData.epoch(mark_idx(3)-1:mark_idx(4)-1), exoData.DesiredTorque_L_(mark_idx(3):mark_idx(4)) - exoData.DesiredTorque_L_(3), exoData.Gait_100_L_(mark_idx(3):mark_idx(4)), exoData.MeasuredTorque_L_(mark_idx(3):mark_idx(4)), exoData.epoch(mark_idx(3):mark_idx(4))-exoData.epoch(mark_idx(3)-1:mark_idx(4)-1));
config3Exo = horzcat(exoData.DesiredTorque_R_(mark_idx(5):mark_idx(6)) - exoData.DesiredTorque_R_(3), exoData.Gait_100_R_(mark_idx(5):mark_idx(6)), exoData.MeasuredTorque_R_(mark_idx(5):mark_idx(6)), exoData.epoch(mark_idx(5):mark_idx(6))-exoData.epoch(mark_idx(5)-1:mark_idx(6)-1), exoData.DesiredTorque_L_(mark_idx(5):mark_idx(6)) - exoData.DesiredTorque_L_(3), exoData.Gait_100_L_(mark_idx(5):mark_idx(6)), exoData.MeasuredTorque_L_(mark_idx(5):mark_idx(6)), exoData.epoch(mark_idx(5):mark_idx(6))-exoData.epoch(mark_idx(5)-1:mark_idx(6)-1));

%% break into each gait cycle
%start with zero torque
zeroTorqueGait_iter = 1; %counts steps
zeroTorqueLeftFootstrikes = []; %stores time of foot strike for left 0 torque
zeroTorqueRightFootstrikes = [];

for i = 1:size(zeroTorqueGait, 1)
    if((zeroTorqueGait.Context(i) == "Left") && (zeroTorqueGait.Name(i) == "Foot Strike"))
        zeroTorqueLeftFootstrikes = cat(1, zeroTorqueLeftFootstrikes, zeroTorqueGait.Time_s_(i));
        zeroTorqueGait_iter = 1 + zeroTorqueGait_iter; 
    end %eoif left & strike
    if((zeroTorqueGait.Context(i) == "Right") && (zeroTorqueGait.Name(i) == "Foot Strike"))
        zeroTorqueRightFootstrikes = cat(1, zeroTorqueRightFootstrikes, zeroTorqueGait.Time_s_(i));
        zeroTorqueGait_iter = 1 + zeroTorqueGait_iter; 
    end %eoif left & strike
end %eo4i

zeroTorqueLeftFootstrikesIdx = []; %store index of footstrike for left 0 torque
zeroTorqueRightFootstrikesIdx = [];

for j = 1:size(zeroTorqueLeftFootstrikes, 1)
    zeroTorqueLeftFootstrikesIdx = cat(1, zeroTorqueLeftFootstrikesIdx, find(abs(zeroTorqueTruth(:, 2) - zeroTorqueLeftFootstrikes(j)) < 0.005));
end %eo4j
for j = 1:size(zeroTorqueRightFootstrikes, 1)
    zeroTorqueRightFootstrikesIdx = cat(1, zeroTorqueRightFootstrikesIdx, find(abs(zeroTorqueTruth(:, 2) - zeroTorqueRightFootstrikes(j)) < 0.005));
end %eo4j

%next config 1
config1Gait_iter = 1;
config1LeftFootstrikes = [];
config1RightFootstrikes = [];

for i = 1:size(config1Gait, 1)
    if((config1Gait.Context(i) == "Left") && (config1Gait.Name(i) == "Foot Strike"))
        config1LeftFootstrikes = cat(1, config1LeftFootstrikes, config1Gait.Time_s_(i));
        config1Gait_iter = 1 + config1Gait_iter; 
    end %eoif left & strike
    if((config1Gait.Context(i) == "Right") && (config1Gait.Name(i) == "Foot Strike"))
        config1RightFootstrikes = cat(1, config1RightFootstrikes, config1Gait.Time_s_(i));
        config1Gait_iter = 1 + config1Gait_iter; 
    end %eoif left & strike
end %eo4i

config1LeftFootstrikesIdx = [];
config1RightFootstrikesIdx = [];

for j = 1:size(config1LeftFootstrikes, 1)
    config1LeftFootstrikesIdx = cat(1, config1LeftFootstrikesIdx, find(abs(config1Truth(:, 2) - config1LeftFootstrikes(j)) < 0.005));
end %eo4j
for j = 1:size(config1RightFootstrikes, 1)
    config1RightFootstrikesIdx = cat(1, config1RightFootstrikesIdx, find(abs(config1Truth(:, 2) - config1RightFootstrikes(j)) < 0.005));
end %eo4j

%next config 2
config2Gait_iter = 1;
config2LeftFootstrikes = [];
config2RightFootstrikes = [];

for i = 1:size(config2Gait, 1)
    if((config2Gait.Context(i) == "Left") && (config2Gait.Name(i) == "Foot Strike"))
        config2LeftFootstrikes = cat(1, config2LeftFootstrikes, config2Gait.Time_s_(i));
        config2Gait_iter = 1 + config2Gait_iter; 
    end %eoif left & strike
    if((config2Gait.Context(i) == "Right") && (config2Gait.Name(i) == "Foot Strike"))
        config2RightFootstrikes = cat(1, config2RightFootstrikes, config2Gait.Time_s_(i));
        config2Gait_iter = 1 + config2Gait_iter; 
    end %eoif left & strike
end %eo4i

config2LeftFootstrikesIdx = [];
config2RightFootstrikesIdx = [];

for j = 1:size(config2LeftFootstrikes, 1)
    config2LeftFootstrikesIdx = cat(1, config2LeftFootstrikesIdx, find(abs(config2Truth(:, 2) - config2LeftFootstrikes(j)) < 0.005));
end %eo4j
for j = 1:size(config2RightFootstrikes, 1)
    config2RightFootstrikesIdx = cat(1, config2RightFootstrikesIdx, find(abs(config2Truth(:, 2) - config2RightFootstrikes(j)) < 0.005));
end %eo4j

%next config 3
config3Gait_iter = 1;
config3LeftFootstrikes = [];
config3RightFootstrikes = [];

for i = 1:size(config3Gait, 1)
    if((config3Gait.Context(i) == "Left") && (config3Gait.Name(i) == "Foot Strike"))
        config3LeftFootstrikes = cat(1, config3LeftFootstrikes, config3Gait.Time_s_(i));
        config3Gait_iter = 1 + config3Gait_iter; 
    end %eoif left & strike
    if((config3Gait.Context(i) == "Right") && (config3Gait.Name(i) == "Foot Strike"))
        config3RightFootstrikes = cat(1, config3RightFootstrikes, config3Gait.Time_s_(i));
        config3Gait_iter = 1 + config3Gait_iter; 
    end %eoif left & strike
end %eo4i

config3LeftFootstrikesIdx = [];
config3RightFootstrikesIdx = [];

for j = 1:size(config3LeftFootstrikes, 1)
    config3LeftFootstrikesIdx = cat(1, config3LeftFootstrikesIdx, find(abs(config3Truth(:, 2) - config3LeftFootstrikes(j)) < 0.005));
end %eo4j
for j = 1:size(config3RightFootstrikes, 1)
    config3RightFootstrikesIdx = cat(1, config3RightFootstrikesIdx, find(abs(config3Truth(:, 2) - config3RightFootstrikes(j)) < 0.005));
end %eo4j

zeroTorqueLeftNumSteps = size(zeroTorqueLeftFootstrikesIdx, 1) - 1;
zeroTorqueRightNumSteps = size(zeroTorqueRightFootstrikesIdx, 1) - 1;

config1LeftNumSteps = size(config1LeftFootstrikesIdx, 1) - 1;
config1RightNumSteps = size(config1RightFootstrikesIdx, 1) - 1;

config2LeftNumSteps = size(config2LeftFootstrikesIdx, 1) - 1;
config2RightNumSteps = size(config2RightFootstrikesIdx, 1) - 1;

config3LeftNumSteps = size(config3LeftFootstrikesIdx, 1) - 1;
config3RightNumSteps = size(config3RightFootstrikesIdx, 1) - 1;

%breakdown exo data into gait cycles

config1ExoRightStepIdx = []; %stores heel strike idx for config 1 right
config1ExoLeftStepIdx = [];

for k = 2:size(config1Exo, 1)
    if((config1Exo(k, 2) > fsr_thresh) && config1Exo(k - 1, 2) < fsr_thresh)
        config1ExoRightStepIdx = cat(1, config1ExoRightStepIdx, k);
    end
    if((config1Exo(k, 6) > fsr_thresh) && config1Exo(k - 1, 6) < fsr_thresh)
        config1ExoLeftStepIdx = cat(1, config1ExoLeftStepIdx, k);
    end
end %eo4k

%set number of step to be the smaller of mocap and exo for right
if(config1RightNumSteps + 1 < size(config1ExoRightStepIdx, 1))
    config1ExoRightStepIdx = config1ExoRightStepIdx(1:config1RightNumSteps + 1);
else
    config1RightFootstrikesIdx = config1RightFootstrikesIdx(1:size(config1ExoRightStepIdx, 1));
    config1RightNumSteps = size(config1ExoRightStepIdx, 1) - 1;
end

if(config1LeftNumSteps + 1 < size(config1ExoLeftStepIdx, 1))
    config1ExoLeftStepIdx = config1ExoLeftStepIdx(1:config1LeftNumSteps + 1);
else
    config1LeftFootstrikesIdx = config1LeftFootstrikesIdx(1:size(config1ExoLeftStepIdx, 1));
    config1LeftNumSteps = size(config1ExoLeftStepIdx, 1) - 1;
end

config2ExoRightStepIdx = [];
config2ExoLeftStepIdx = [];

for k = 2:size(config2Exo, 1)
    if((config2Exo(k, 2) > fsr_thresh) && config2Exo(k - 1, 2) < fsr_thresh)
        config2ExoRightStepIdx = cat(1, config2ExoRightStepIdx, k);
    end
    if((config2Exo(k, 6) > fsr_thresh) && config2Exo(k - 1, 6) < fsr_thresh)
        config2ExoLeftStepIdx = cat(1, config2ExoLeftStepIdx, k);
    end
end %eo4k

if(config2RightNumSteps + 1 < size(config2ExoRightStepIdx, 1))
    config2ExoRightStepIdx = config2ExoRightStepIdx(1:config2RightNumSteps + 1);
else
    config2RightFootstrikesIdx = config2RightFootstrikesIdx(1:size(config2ExoRightStepIdx, 1));
    config2RightNumSteps = size(config2ExoRightStepIdx, 1) - 1;
end

if(config2LeftNumSteps + 1 < size(config2ExoLeftStepIdx, 1))
    config2ExoLeftStepIdx = config2ExoLeftStepIdx(1:config2LeftNumSteps + 1);
else
    config2LeftFootstrikesIdx = config2LeftFootstrikesIdx(1:size(config2ExoLeftStepIdx, 1));
    config2LeftNumSteps = size(config2ExoLeftStepIdx, 1) - 1;
end


config3ExoRightStepIdx = [];
config3ExoLeftStepIdx = [];

for k = 2:size(config3Exo, 1)
    if((config3Exo(k, 2) > fsr_thresh) && config3Exo(k - 1, 2) < fsr_thresh)
        config3ExoRightStepIdx = cat(1, config3ExoRightStepIdx, k);
    end
    if((config3Exo(k, 6) > fsr_thresh) && config3Exo(k - 1, 6) < fsr_thresh)
        config3ExoLeftStepIdx = cat(1, config3ExoLeftStepIdx, k);
    end
end %eo4k

if(config3RightNumSteps + 1 < size(config3ExoRightStepIdx, 1))
    config3ExoRightStepIdx = config3ExoRightStepIdx(1:config3RightNumSteps + 1);
else
    config3RightFootstrikesIdx = config3RightFootstrikesIdx(1:size(config3ExoRightStepIdx, 1));
    config3RightNumSteps = size(config3ExoRightStepIdx, 1) - 1;
end

if(config3LeftNumSteps + 1 < size(config3ExoLeftStepIdx, 1))
    config3ExoLeftStepIdx = config3ExoLeftStepIdx(1:config3LeftNumSteps + 1);
else
    config3LeftFootstrikesIdx = config3LeftFootstrikesIdx(1:size(config3ExoLeftStepIdx, 1));
    config3LeftNumSteps = size(config3ExoLeftStepIdx, 1) - 1;
end

%store all data relevant to 1 config and right side in one matrix
rightStepData1 = [];
rightStepData1Idx = 1;
rightStepData2 = [];
rightStepData2Idx = 1;
rightStepData3 = [];
rightStepData3Idx = 1;

for i = 1:3
    if i == 1
        numsteps = config1RightNumSteps;
    elseif i == 2
        numsteps = config2RightNumSteps;
    else %i ==3
        numsteps = config3RightNumSteps;
    end
    for j = 1:numsteps
        %resample
        if i == 1
            rightStepData1 = cat(1, rightStepData1, cat(2, cat(2, config1Exo(config1ExoRightStepIdx(j):config1ExoRightStepIdx(j+1), 1:4), linspace(0, 100, config1ExoRightStepIdx(j+1)-config1ExoRightStepIdx(j)+1)'), resample(config1Truth(config1RightFootstrikesIdx(j):config1RightFootstrikesIdx(j+1),3), config1ExoRightStepIdx(j+1)-config1ExoRightStepIdx(j)+1, config1RightFootstrikesIdx(j+1)-config1RightFootstrikesIdx(j)+1)));
            rightStepData1Idx = cat(1, rightStepData1Idx, size(rightStepData1, 1));
        elseif i == 2
            rightStepData2 = cat(1, rightStepData2, cat(2, cat(2, config2Exo(config2ExoRightStepIdx(j):config2ExoRightStepIdx(j+1), 1:4), linspace(0, 100, config2ExoRightStepIdx(j+1)-config2ExoRightStepIdx(j)+1)'), resample(config2Truth(config2RightFootstrikesIdx(j):config2RightFootstrikesIdx(j+1),3), config2ExoRightStepIdx(j+1)-config2ExoRightStepIdx(j)+1, config2RightFootstrikesIdx(j+1)-config2RightFootstrikesIdx(j)+1)));
            rightStepData2Idx = cat(1, rightStepData2Idx, size(rightStepData2, 1));
        else
            rightStepData3 = cat(1, rightStepData3, cat(2, cat(2, config3Exo(config3ExoRightStepIdx(j):config3ExoRightStepIdx(j+1), 1:4), linspace(0, 100, config3ExoRightStepIdx(j+1)-config3ExoRightStepIdx(j)+1)'), resample(config3Truth(config3RightFootstrikesIdx(j):config3RightFootstrikesIdx(j+1),3), config3ExoRightStepIdx(j+1)-config3ExoRightStepIdx(j)+1, config3RightFootstrikesIdx(j+1)-config3RightFootstrikesIdx(j)+1)));
            rightStepData3Idx = cat(1, rightStepData3Idx, size(rightStepData3, 1));
        end
    end
end

%right side

%break down into training and testing data

trainingDataRight = [];
testingDataRight = [];

for iter = 1:3
    if iter == 1
        numsteps = config1RightNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataRight = cat(1, testingDataRight, rightStepData1(rightStepData1Idx(jter):rightStepData1Idx(jter+1),:));
                testingDataRight = cat(1, testingDataRight, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataRight = cat(1, trainingDataRight, rightStepData1(rightStepData1Idx(jter):rightStepData1Idx(jter+1),:));
                trainingDataRight = cat(1, trainingDataRight, [-25, -25, -25, -25, -25, -25]);
            end
        end
    elseif iter == 2
        numsteps = config2RightNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataRight = cat(1, testingDataRight, rightStepData2(rightStepData2Idx(jter):rightStepData2Idx(jter+1),:));
                testingDataRight = cat(1, testingDataRight, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataRight = cat(1, trainingDataRight, rightStepData2(rightStepData2Idx(jter):rightStepData2Idx(jter+1),:));
                trainingDataRight = cat(1, trainingDataRight, [-25, -25, -25, -25, -25, -25]);
            end
        end
    else %iter ==3
        numsteps = config3RightNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataRight = cat(1, testingDataRight, rightStepData3(rightStepData3Idx(jter):rightStepData3Idx(jter+1),:));
                testingDataRight = cat(1, testingDataRight, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataRight = cat(1, trainingDataRight, rightStepData3(rightStepData3Idx(jter):rightStepData3Idx(jter+1),:));
                trainingDataRight = cat(1, trainingDataRight, [-25, -25, -25, -25, -25, -25]);
            end
        end
    end
end


%store all data relevant to 1 config and left side in one matrix
leftStepData1 = [];
leftStepData1Idx = 1;
leftStepData2 = [];
leftStepData2Idx = 1;
leftStepData3 = [];
leftStepData3Idx = 1;

for i = 1:3
    if i == 1
        numsteps = config1LeftNumSteps;
    elseif i == 2
        numsteps = config2LeftNumSteps;
    else %i ==3
        numsteps = config3LeftNumSteps;
    end
    for j = 1:numsteps
        %resample
        if i == 1
            leftStepData1 = cat(1, leftStepData1, cat(2, cat(2, config1Exo(config1ExoLeftStepIdx(j):config1ExoLeftStepIdx(j+1), 5:8), linspace(0, 100, config1ExoLeftStepIdx(j+1)-config1ExoLeftStepIdx(j)+1)'), resample(config1Truth(config1LeftFootstrikesIdx(j):config1LeftFootstrikesIdx(j+1),3), config1ExoLeftStepIdx(j+1)-config1ExoLeftStepIdx(j)+1, config1LeftFootstrikesIdx(j+1)-config1LeftFootstrikesIdx(j)+1)));
            leftStepData1Idx = cat(1, leftStepData1Idx, size(leftStepData1, 1));
        elseif i == 2
            leftStepData2 = cat(1, leftStepData2, cat(2, cat(2, config2Exo(config2ExoLeftStepIdx(j):config2ExoLeftStepIdx(j+1), 5:8), linspace(0, 100, config2ExoLeftStepIdx(j+1)-config2ExoLeftStepIdx(j)+1)'), resample(config2Truth(config2LeftFootstrikesIdx(j):config2LeftFootstrikesIdx(j+1),3), config2ExoLeftStepIdx(j+1)-config2ExoLeftStepIdx(j)+1, config2LeftFootstrikesIdx(j+1)-config2LeftFootstrikesIdx(j)+1)));
            leftStepData2Idx = cat(1, leftStepData2Idx, size(leftStepData2, 1));
        else
            leftStepData3 = cat(1, leftStepData3, cat(2, cat(2, config3Exo(config3ExoLeftStepIdx(j):config3ExoLeftStepIdx(j+1), 5:8), linspace(0, 100, config3ExoLeftStepIdx(j+1)-config3ExoLeftStepIdx(j)+1)'), resample(config3Truth(config3LeftFootstrikesIdx(j):config3LeftFootstrikesIdx(j+1),3), config3ExoLeftStepIdx(j+1)-config3ExoLeftStepIdx(j)+1, config3LeftFootstrikesIdx(j+1)-config3LeftFootstrikesIdx(j)+1)));
            leftStepData3Idx = cat(1, leftStepData3Idx, size(leftStepData3, 1));
        end
    end
end

%left side

%break down into training and testing data

trainingDataLeft = [];
testingDataLeft = [];

for iter = 1:3
    if iter == 1
        numsteps = config1LeftNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataLeft = cat(1, testingDataLeft, leftStepData1(leftStepData1Idx(jter):leftStepData1Idx(jter+1),:));
                testingDataLeft = cat(1, testingDataLeft, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataLeft = cat(1, trainingDataLeft, leftStepData1(leftStepData1Idx(jter):leftStepData1Idx(jter+1),:));
                trainingDataLeft = cat(1, trainingDataLeft, [-25, -25, -25, -25, -25, -25]);
            end
        end
    elseif iter == 2
        numsteps = config2LeftNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataLeft = cat(1, testingDataLeft, leftStepData2(leftStepData2Idx(jter):leftStepData2Idx(jter+1),:));
                testingDataLeft = cat(1, testingDataLeft, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataLeft = cat(1, trainingDataLeft, leftStepData2(leftStepData2Idx(jter):leftStepData2Idx(jter+1),:));
                trainingDataLeft = cat(1, trainingDataLeft, [-25, -25, -25, -25, -25, -25]);
            end
        end
    else %iter ==3
        numsteps = config3LeftNumSteps;
        for jter = 1:numsteps
            r = randi(10, floor(numsteps*.2), 1);
            if find(r == jter)
                testingDataLeft = cat(1, testingDataLeft, leftStepData3(leftStepData3Idx(jter):leftStepData3Idx(jter+1),:));
                testingDataLeft = cat(1, testingDataLeft, [-25, -25, -25, -25, -25, -25]);
            else
                trainingDataLeft = cat(1, trainingDataLeft, leftStepData3(leftStepData3Idx(jter):leftStepData3Idx(jter+1),:));
                trainingDataLeft = cat(1, trainingDataLeft, [-25, -25, -25, -25, -25, -25]);
            end
        end
    end
end

writematrix(testingDataLeft, 'testingDataLeftHipAngle.csv')
writematrix(testingDataRight, 'testingDataRightHipAngle.csv')

writematrix(trainingDataLeft, 'trainingDataLeftHipAngle.csv')
writematrix(trainingDataRight, 'trainingDataRightHipAngle.csv')

figure()
plot(trainingDataRight(:,1))
hold on
plot(trainingDataRight(:,2))
plot(trainingDataRight(:,3))
plot(trainingDataRight(:,4))
plot(trainingDataRight(:,5)/100.0)
plot(trainingDataRight(:,6)/180*3.14)
