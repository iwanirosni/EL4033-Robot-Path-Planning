%% SCENARIO 2: DQN ROBOT NAVIGATION (10% OBSTACLES) - 5 SEEDS
clear; clc; close all;

mapSize = 20;
start = [2 2];
goal  = [19 19];
seeds = [10 20 30 40 50];
numSeeds = length(seeds);

% Parameter diselaraskan dengan Scenario 4
numEpisodes = 1000;
maxSteps = 300;
learningRate = 0.0003;
gamma = 0.99;
epsilon = 1.0;
epsilonMin = 0.02;
epsilonDecay = 0.995;
miniBatchSize = 64;
replayBufferSize = 20000;
trainFrequency = 4;
targetUpdateFrequency = 200;

rewardStep = -1;
rewardProgress = 3;
rewardGoal = 150;
rewardRevisit = -5;
rewardDeadEnd = -20;

numStates = 2*mapSize*mapSize + 4;
numActions = 4;
moves = [0 1; 0 -1; -1 0; 1 0];

results = struct('seed', num2cell(seeds), 'success', 0, 'pathLength', 0, 'collisionAttempts', 0, 'evalTime', 0, 'trainTime', 0, 'trainingSuccessRate', 0, 'actualDensity', 0);

for s = 1:numSeeds
    fprintf('\n========== SEED %d (%d/%d) ==========\n', seeds(s), s, numSeeds);
    
    load(sprintf('map_S1_seed%d.mat', seeds(s)), 'map');
    actualDensity = mean(map(:));
    
    layers = [
        featureInputLayer(numStates, 'Normalization', 'none')
        fullyConnectedLayer(128)
        reluLayer
        fullyConnectedLayer(128)
        reluLayer
        fullyConnectedLayer(numActions)
    ];
    net = dlnetwork(layers);
    targetNet = net;
    
    stateBuffer = zeros(numStates, replayBufferSize, 'single');
    nextStateBuffer = zeros(numStates, replayBufferSize, 'single');
    actionBuffer = zeros(1, replayBufferSize);
    rewardBuffer = zeros(1, replayBufferSize);
    doneBuffer = zeros(1, replayBufferSize);
    bufferCount = 0; bufferPosition = 1;
    averageGrad = []; averageSqGrad = []; trainingIteration = 0; globalStep = 0;
    episodeRewards = zeros(numEpisodes, 1); successHistory = zeros(numEpisodes, 1);
    epsilon = 1.0;
    
    trainingTimer = tic;
    
    for episode = 1:numEpisodes
        robotPosition = start;
        visitedPositions = false(mapSize, mapSize);
        visitedPositions(start(2), start(1)) = true;
        totalReward = 0; reachedGoal = false;
        
        state = encodeState(map, visitedPositions, robotPosition, goal, mapSize);
        
        for step = 1:maxSteps
            validActions = getValidActions(robotPosition, map, moves);
            if isempty(validActions), break; end
            
            if rand < epsilon
                action = validActions(randi(numel(validActions)));
            else
                qValues = predict(net, dlarray(state, 'CB'));
                qData = double(extractdata(qValues)); qData = qData(:);
                invalidActions = setdiff(1:numActions, validActions);
                qData(invalidActions) = -inf;
                [~, action] = max(qData);
            end
            
            oldPosition = robotPosition;
            nextPosition = robotPosition + moves(action,:);
            oldDistance = sum(abs(oldPosition - goal));
            newDistance = sum(abs(nextPosition - goal));
            progress = oldDistance - newDistance;
            reward = rewardStep + rewardProgress * progress;
            
            if visitedPositions(nextPosition(2), nextPosition(1))
                reward = reward + rewardRevisit;
            end
            
            robotPosition = nextPosition;
            visitedPositions(robotPosition(2), robotPosition(1)) = true;
            done = false;
            
            if isequal(robotPosition, goal)
                reward = rewardGoal; reachedGoal = true; done = true;
            else
                nextValid = getValidActions(robotPosition, map, moves);
                if isempty(nextValid), reward = reward + rewardDeadEnd; done = true; end
                if step == maxSteps, done = true; end
            end
            
            nextState = encodeState(map, visitedPositions, robotPosition, goal, mapSize);
            stateBuffer(:,bufferPosition) = state;
            nextStateBuffer(:,bufferPosition) = nextState;
            actionBuffer(bufferPosition) = action;
            rewardBuffer(bufferPosition) = reward;
            doneBuffer(bufferPosition) = double(done);
            bufferPosition = mod(bufferPosition, replayBufferSize) + 1;
            bufferCount = min(bufferCount + 1, replayBufferSize);
            totalReward = totalReward + reward;
            state = nextState; globalStep = globalStep + 1;
            
            if bufferCount >= miniBatchSize && mod(globalStep, trainFrequency) == 0
                indices = randperm(bufferCount, miniBatchSize);
                batchStates = stateBuffer(:, indices);
                batchNextStates = nextStateBuffer(:, indices);
                batchActions = actionBuffer(indices);
                batchRewards = rewardBuffer(indices);
                batchDone = doneBuffer(indices);
                
                nextQ = predict(targetNet, dlarray(batchNextStates, 'CB'));
                nextQData = double(extractdata(nextQ));
                maxNextQ = zeros(1, miniBatchSize);
                
                for j = 1:miniBatchSize
                    if batchDone(j) == 1, maxNextQ(j) = 0; continue; end
                    nextVisited = reshape(batchNextStates(mapSize*mapSize+1:2*mapSize*mapSize, j), mapSize, mapSize) > 0.5;
                    nextX = round(batchNextStates(end-3, j) * mapSize);
                    nextY = round(batchNextStates(end-2, j) * mapSize);
                    nextPos = [nextX nextY];
                    validNext = getValidActions(nextPos, map, moves);
                    if isempty(validNext), maxNextQ(j) = 0;
                    else, maxNextQ(j) = max(nextQData(validNext, j)); end
                end
                
                currentQ = predict(net, dlarray(batchStates, 'CB'));
                targetQ = double(extractdata(currentQ));
                for j = 1:miniBatchSize
                    targetQ(batchActions(j), j) = batchRewards(j) + gamma*(1-batchDone(j))*maxNextQ(j);
                end
                
                [gradients, loss] = dlfeval(@modelGradients, net, dlarray(batchStates, 'CB'), dlarray(single(targetQ), 'CB')); %#ok<ASGLU>
                trainingIteration = trainingIteration + 1;
                [net, averageGrad, averageSqGrad] = adamupdate(net, gradients, averageGrad, averageSqGrad, trainingIteration, learningRate);
                
                if mod(trainingIteration, targetUpdateFrequency) == 0
                    targetNet = net;
                end
            end
            if done, break; end
        end
        
        episodeRewards(episode) = totalReward;
        successHistory(episode) = reachedGoal;
        epsilon = max(epsilonMin, epsilon * epsilonDecay);
        
        if mod(episode, 100) == 0
            recentSuccess = mean(successHistory(max(1,episode-49):episode)) * 100;
            fprintf('Episode %d/%d | Reward: %.1f | Success Rate: %.1f%%\n', episode, numEpisodes, totalReward, recentSuccess);
        end
    end
    
    trainingTime = toc(trainingTimer);
    fprintf('Training completed in %.1f s | Training success: %.1f%%\n', trainingTime, mean(successHistory)*100);
    
    % --- BAHAGIAN EVALUATION (BETULKAN ANIMASI DI SINI) ---
    evalTimer = tic;
    robotPosition = start;
    testVisited = false(mapSize, mapSize); testVisited(start(2), start(1)) = true;
    pathLength = 0; reachedGoal = false; collisionAttempts = 0; testMaxSteps = 300;
    
    % Simpan path sebenar bermula dari start
    robotPath = start; 
    
    for step = 1:testMaxSteps
        state = encodeState(map, testVisited, robotPosition, goal, mapSize);
        qValues = predict(net, dlarray(state, 'CB'));
        qData = double(extractdata(qValues)); qData = qData(:);
        
        validActions = getValidActions(robotPosition, map, moves);
        [~, rawAction] = max(qData);
        if ~ismember(rawAction, validActions), collisionAttempts = collisionAttempts + 1; end
        
        invalidActions = setdiff(1:numActions, validActions);
        qData(invalidActions) = -inf;
        [~, action] = max(qData);
        
        nextPosition = robotPosition + moves(action, :);
        robotPosition = nextPosition; pathLength = pathLength + 1;
        testVisited(robotPosition(2), robotPosition(1)) = true;
        
        % Rekod setiap langkah!
        robotPath = [robotPath; robotPosition]; 
        
        if isequal(robotPosition, goal), reachedGoal = true; break; end
    end
    evalTime = toc(evalTimer);
    
    fprintf('Evaluation: Success=%d, PathLength=%d, CollisionAttempts=%d\n', reachedGoal, pathLength, collisionAttempts);
    
    results(s).success = reachedGoal;
    results(s).pathLength = pathLength;
    results(s).collisionAttempts = collisionAttempts;
    results(s).evalTime = evalTime;
    results(s).trainTime = trainingTime;
    results(s).trainingSuccessRate = mean(successHistory);
    results(s).actualDensity = actualDensity;
    
    save(sprintf('dqn_s2_seed%d.mat', seeds(s)), 'net', 'map', 'start', 'goal');
    
    % Animasi HANYA untuk seed pertama
    if s == 1
        figure;
        imagesc(map); colormap([1 1 1;0 0 0]); axis equal tight; set(gca,'YDir','normal'); hold on;
        plot(start(1),start(2),'go','MarkerSize',12,'MarkerFaceColor','g');
        plot(goal(1),goal(2),'r*','MarkerSize',14,'LineWidth',2);
        
        % Plot path
        plot(robotPath(:,1), robotPath(:,2), 'b--', 'LineWidth', 1.5);
        
        title('DQN Path (10% Obstacles)'); 
        legend('Start','Goal','Path');
        drawnow;
        
        % Animate robot movement
        robot = plot(robotPath(1,1), robotPath(1,2), 'mo', 'MarkerSize', 12, 'MarkerFaceColor', 'm');
        for i = 1:size(robotPath,1)
            set(robot, 'XData', robotPath(i,1), 'YData', robotPath(i,2));
            drawnow; pause(0.05);
        end
    end
end

fprintf('\n===== SCENARIO 2 SUMMARY =====\n');
fprintf('Success Rate:            %.1f%%\n', mean([results.success])*100);
fprintf('Path Length:             %.2f ± %.2f\n', mean([results.pathLength]), std([results.pathLength]));
fprintf('Collision Attempts:      %.2f ± %.2f\n', mean([results.collisionAttempts]), std([results.collisionAttempts]));
fprintf('Eval Time:               %.4f ± %.4f s\n', mean([results.evalTime]), std([results.evalTime]));
fprintf('Train Time:              %.1f ± %.1f s\n', mean([results.trainTime]), std([results.trainTime]));
fprintf('Training Success Rate:   %.2f%% ± %.2f%%\n', mean([results.trainingSuccessRate])*100, std([results.trainingSuccessRate])*100);

T = struct2table(results);
writetable(T, 'scenario2_results.csv');
disp('Results saved to scenario2_results.csv');

function state = encodeState(map, visitedPositions, robotPosition, goal, mapSize)
    state = [single(map(:)); single(visitedPositions(:)); single(robotPosition(1)/mapSize); ...
             single(robotPosition(2)/mapSize); single(goal(1)/mapSize); single(goal(2)/mapSize)];
end
function validActions = getValidActions(position, map, moves)
    mapSize = size(map, 1); validActions = [];
    for a = 1:size(moves, 1)
        candidate = position + moves(a, :);
        valid = candidate(1) >= 1 && candidate(1) <= mapSize && candidate(2) >= 1 && candidate(2) <= mapSize;
        if valid, valid = map(candidate(2), candidate(1)) == 0; end
        if valid, validActions(end+1) = a; end
    end
end
function [gradients, loss] = modelGradients(net, dlX, dlTarget)
    dlYPred = forward(net, dlX);
    loss = mean((dlYPred - dlTarget).^2, 'all');
    gradients = dlgradient(loss, net.Learnables);
end