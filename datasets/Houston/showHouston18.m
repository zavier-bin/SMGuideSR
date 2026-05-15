clc; clear; close all;

% 读取数据
% 假设 Houston18.mat 中包含高光谱数据矩阵
if exist('Houston18.mat', 'file')
    data_info = load('Houston18.mat');
    names = fieldnames(data_info);
    img_data = data_info.(names{1});
    fprintf('Loaded data from Houston18.mat, variable name: %s, size: %s\n', names{1}, mat2str(size(img_data)));
else
    error('Houston18.mat not found');
end

% 读取 Ground Truth
% 假设 Houston18_GT.mat 中包含标签矩阵
if exist('Houston18_GT.mat', 'file')
    gt_info = load('Houston18_GT.mat');
    names = fieldnames(gt_info);
    gt_data = gt_info.(names{1});
    fprintf('Loaded ground truth from Houston18_GT.mat, variable name: %s, size: %s\n', names{1}, mat2str(size(gt_data)));
else
    error('Houston18_GT.mat not found');
end

% 选取 RGB 通道
% Houston18 通常波段数较多，这里选取几个代表性波段进行假彩色显示
% 如果波段数足够，尝试选取 [29, 26, 19](1-based) 类似分布，或者前三个
[H, W, C] = size(img_data);
if C >= 48
    matlab_bands = [30, 27, 20];
elseif C >= 3
    matlab_bands = [3, 2, 1];
else
    matlab_bands = [1, 1, 1];
end

fprintf('Selected bands (1-based): %s\n', mat2str(matlab_bands));

% 归一化数据
img_data = double(img_data);
min_val = min(img_data(:));
max_val = max(img_data(:));
if max_val > min_val
    img_data = (img_data - min_val) / (max_val - min_val);
end

% 提取波段
img_rgb = img_data(:, :, matlab_bands);

% 统计 Ground Truth 类别占比
gt = double(gt_data);
total_pixels = numel(gt);
background_count = sum(gt == 0, 'all');
labeled_pixels = total_pixels - background_count;
classes = unique(gt);
classes(classes == 0) = [];
counts = zeros(size(classes));
for k = 1:numel(classes)
    counts(k) = sum(gt == classes(k), 'all');
end
percentages = counts / max(labeled_pixels, 1) * 100; % 防止除零
bg_percentage = background_count / total_pixels * 100;
labeled_percentage = labeled_pixels / total_pixels * 100;

fprintf('Ground Truth Class Distribution (excluding background):\n');
for k = 1:numel(classes)
    fprintf('  Class %d: %d pixels (%.2f%% of labeled)\n', classes(k), counts(k), percentages(k));
end
fprintf('Background: %d pixels (%.2f%% of total)\n', background_count, bg_percentage);
fprintf('Labeled pixels: %d (%.2f%% of total)\n', labeled_pixels, labeled_percentage);

% 创建图形窗口
figure('Name', 'Houston18 Dataset Visualization', 'NumberTitle', 'off', 'Position', [100, 100, 1200, 600]);

% 显示 RGB 图像
subplot(1, 3, 1);
imshow(img_rgb);
title(['False Color RGB (Bands: ' mat2str(matlab_bands) ')']);

% 显示测试区域 (Top 256)
test_split_height = 256;
subplot(1, 3, 2);
if H >= test_split_height
    imshow(img_rgb(1:test_split_height, :, :));
    title(['Test Region (Top ' num2str(test_split_height) ' rows)']);
else
    text(0.5, 0.5, 'Image too small for split', 'HorizontalAlignment', 'center');
end

% 显示 Ground Truth
subplot(1, 3, 3);
% 使用 label2rgb 生成彩色标签图
% 'jet' 是颜色映射，'k' 表示背景（0值）显示为黑色
% shuffle 可以让相邻类别的颜色差异更大，便于区分
imshow(label2rgb(gt_data, 'jet', 'k', 'shuffle'));
title('Ground Truth (Different Colors per Class)');

% 保存结果图（可选）
% saveas(gcf, 'Houston18_Visualization.png');
