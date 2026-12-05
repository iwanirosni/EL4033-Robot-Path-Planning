%% SCENARIO 1: A* PATH PLANNING (10% OBSTACLES) - 5 SEEDS
clear; clc; close all;

mapSize = 20;
obstacleDensity = 0.10;
start = [2 2];
goal  = [19 19];
seeds = [10 20 30 40 50];
numSeeds = length(seeds);

results = struct('seed', num2cell(seeds), 'pathFound', 0, 'pathLength', 0, 'computationTime', 0, 'nodesExpanded', 0, 'actualDensity', 0);

for s = 1:numSeeds
    rng(seeds(s), 'twister');
    map = rand(mapSize, mapSize) < obstacleDensity;
    map(start(2), start(1)) = 0;
    map(goal(2), goal(1)) = 0;
    actualDensity = mean(map(:));
    
    % Simpan map untuk perbandingan nanti
    save(sprintf('map_S1_seed%d.mat', seeds(s)), 'map');
    
    tic;
    startRC = [start(2), start(1)];
    goalRC  = [goal(2), goal(1)];
    gScore = inf(mapSize, mapSize); fScore = inf(mapSize, mapSize);
    openSet = false(mapSize, mapSize); closedSet = false(mapSize, mapSize);
    cameFrom = zeros(mapSize, mapSize);
    gScore(startRC(1), startRC(2)) = 0;
    fScore(startRC(1), startRC(2)) = abs(startRC(1)-goalRC(1)) + abs(startRC(2)-goalRC(2));
    openSet(startRC(1), startRC(2)) = true;
    moves = [0 1; 1 0; 0 -1; -1 0];
    nodesExpanded = 0; pathFound = false;
    
    while any(openSet(:))
        tempScore = fScore; tempScore(~openSet) = inf;
        [~, idx] = min(tempScore(:));
        [currentRow, currentCol] = ind2sub(size(map), idx);
        if currentRow == goalRC(1) && currentCol == goalRC(2)
            pathFound = true; break;
        end
        openSet(currentRow, currentCol) = false;
        closedSet(currentRow, currentCol) = true;
        nodesExpanded = nodesExpanded + 1;
        for k = 1:4
            newRow = currentRow + moves(k,1); newCol = currentCol + moves(k,2);
            if newRow < 1 || newRow > mapSize || newCol < 1 || newCol > mapSize, continue; end
            if map(newRow,newCol) == 1 || closedSet(newRow,newCol), continue; end
            tentativeG = gScore(currentRow,currentCol) + 1;
            if tentativeG < gScore(newRow,newCol)
                cameFrom(newRow,newCol) = idx;
                gScore(newRow,newCol) = tentativeG;
                h = abs(newRow-goalRC(1)) + abs(newCol-goalRC(2));
                fScore(newRow,newCol) = tentativeG + h;
                openSet(newRow,newCol) = true;
            end
        end
    end
    computationTime = toc;
    
    pathLength = 0;
    if pathFound
        startIdx = sub2ind(size(map), startRC(1), startRC(2));
        goalIdx = sub2ind(size(map), goalRC(1), goalRC(2));
        pathIdx = goalIdx;
        while pathIdx(1) ~= startIdx
            parent = cameFrom(pathIdx(1));
            if parent == 0, pathFound = false; break; end
            pathIdx = [parent pathIdx];
        end
        if pathFound, pathLength = length(pathIdx) - 1; end
    end
    
    results(s).pathFound = pathFound;
    results(s).pathLength = pathLength;
    results(s).computationTime = computationTime;
    results(s).nodesExpanded = nodesExpanded;
    results(s).actualDensity = actualDensity;
    
    fprintf('Seed %d: Found=%d, PathLength=%d, Time=%.4fs\n', seeds(s), pathFound, pathLength, computationTime);
    
    % ANIMASI HANYA UNTUK SEED PERTAMA (supaya tak makan masa)
    if s == 1 && pathFound
        figure;
        imagesc(map); colormap([1 1 1; 0 0 0]); axis equal tight; set(gca, 'YDir', 'normal'); hold on;
        plot(start(1), start(2), 'go', 'MarkerSize', 12, 'MarkerFaceColor', 'g');
        plot(goal(1), goal(2), 'r*', 'MarkerSize', 14, 'LineWidth', 2);
        [pathRows, pathCols] = ind2sub(size(map), pathIdx);
        plot(pathCols, pathRows, 'b-', 'LineWidth', 2.5);
        title('A* Path (10% Obstacles)'); 
        legend('Start', 'Goal', 'A* Path');
        drawnow;
        pause(1);
        robot = plot(pathCols(1), pathRows(1), 'mo', 'MarkerSize', 10, 'MarkerFaceColor', 'm');
        for i = 1:length(pathCols)
            set(robot, 'XData', pathCols(i), 'YData', pathRows(i));
            drawnow; pause(0.05);
        end
    end
end

% Summary
fprintf('\n===== SCENARIO 1 SUMMARY =====\n');
fprintf('Success Rate:     %.1f%%\n', mean([results.pathFound])*100);
fprintf('Path Length:      %.2f ± %.2f\n', mean([results.pathLength]), std([results.pathLength]));
fprintf('Computation Time: %.6f ± %.6f s\n', mean([results.computationTime]), std([results.computationTime]));
fprintf('Nodes Expanded:   %.2f ± %.2f\n', mean([results.nodesExpanded]), std([results.nodesExpanded]));

T = struct2table(results);
writetable(T, 'scenario1_results.csv');
disp('Results saved to scenario1_results.csv');