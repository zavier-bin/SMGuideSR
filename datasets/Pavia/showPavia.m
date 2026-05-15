clc; clear; close all;

% 读取数据
% 假设 Pavia.mat 中包含高光谱数据矩阵
if exist('Pavia.mat', 'file')
    data_info = load('Pavia.mat');
    names = fieldnames(data_info);
    pavia = data_info.(names{1});
    fprintf('Loaded data from Pavia.mat, variable name: %s, size: %s\n', names{1}, mat2str(size(pavia)));
else
    error('Pavia.mat not found');
end

% 读取 Ground Truth
% 假设 Pavia_gt.mat 中包含标签矩阵
if exist('Pavia_gt.mat', 'file')
    gt_info = load('Pavia_gt.mat');
    names = fieldnames(gt_info);
    pavia_gt = gt_info.(names{1});
    fprintf('Loaded ground truth from Pavia_gt.mat, variable name: %s, size: %s\n', names{1}, mat2str(size(pavia_gt)));
else
    error('Pavia_gt.mat not found');
end

% 选取 RGB 通道
% 用户请求: [64, 27, 0]
% MATLAB 索引从 1 开始，且用户输入包含 0，推测为 0-based 索引。
% 对应 MATLAB 索引: [65, 28, 1]
user_bands_0_based = [64, 27, 0];
matlab_bands = user_bands_0_based + 1;

fprintf('Selected bands (0-based): %s\n', mat2str(user_bands_0_based));
fprintf('Selected bands (1-based): %s\n', mat2str(matlab_bands));

% 归一化 Pavia 数据
pavia = double(pavia);
min_val = min(pavia(:));
max_val = max(pavia(:));
if max_val > min_val
    pavia = (pavia - min_val) / (max_val - min_val);
end

% 提取波段
img_rgb = pavia(:, :, matlab_bands);

% 创建图形窗口
figure('Name', 'Pavia Dataset Visualization', 'NumberTitle', 'off', 'Position', [100, 100, 1200, 600]);

% 显示 RGB 图像
subplot(1, 3, 1);
imshow(img_rgb);
title(['False Color RGB (Bands: ' num2str(user_bands_0_based) ')']);

subplot(1, 3, 2);
imshow(img_rgb(:, 1:224, :));
title(['False Color RGB (left part )(Bands: ' num2str(user_bands_0_based) ')']);

% 显示 Ground Truth
subplot(1, 3, 3);
% 使用 label2rgb 生成彩色标签图
% 'jet' 是颜色映射，'k' 表示背景（0值）显示为黑色
% shuffle 可以让相邻类别的颜色差异更大，便于区分
imshow(label2rgb(pavia_gt, 'jet', 'k', 'shuffle'));
title('Ground Truth (Different Colors per Class)');

% 保存结果图（可选）
% saveas(gcf, 'Pavia_Visualization.png');
