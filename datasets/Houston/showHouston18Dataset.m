clc; clear; close all;

% 配置路径
test_dir = './test/';
train_dir = './train/';

% 配置 RGB 通道 (1-based)
% 这里使用默认的 [48, 32, 16] 或者根据实际情况调整
% 为了通用性，我们在函数内部动态检查通道数
default_bands = [48, 32, 16];

% 创建统一的图形窗口
figure('Name', 'Houston18 Dataset Samples (Test vs Train)', 'NumberTitle', 'off', 'Position', [100, 100, 1500, 600]);

% 随机抽取并展示 Test 集样本 (第1行)
fprintf('Processing Test Set...\n');
show_random_sample(test_dir, 'Test Set', default_bands, 1);

% 随机抽取并展示 Train 集样本 (第2行)
fprintf('Processing Train Set...\n');
show_random_sample(train_dir, 'Train Set', default_bands, 2);

%% 核心展示函数
function show_random_sample(data_dir, title_prefix, bands, row_idx)
    % 获取所有 .mat 文件
    files = dir(fullfile(data_dir, '*.mat'));
    if isempty(files)
        fprintf('Warning: No .mat files found in %s\n', data_dir);
        return;
    end

    % 随机选择一个文件
    idx = randi(length(files));
    file_name = files(idx).name;
    file_path = fullfile(data_dir, file_name);

    fprintf('Selected file: %s\n', file_path);

    % 加载数据
    data = load(file_path);
    % 预期包含: hr, lrx2, lrx4, lrx8, gt

    % 计算 subplot 索引偏移
    base_idx = (row_idx - 1) * 5;

    % 1. 展示 HR
    subplot(2, 5, base_idx + 1);
    show_rgb_image(data.hr, bands, [title_prefix ' - HR']);
    ylabel(file_name, 'Interpreter', 'none', 'FontWeight', 'bold'); % 在左侧显示文件名

    % 2. 展示 LR x2
    subplot(2, 5, base_idx + 2);
    show_rgb_image(data.lrx2, bands, 'LR x2');

    % 3. 展示 LR x4
    subplot(2, 5, base_idx + 3);
    show_rgb_image(data.lrx4, bands, 'LR x4');

    % 4. 展示 LR x8
    subplot(2, 5, base_idx + 4);
    show_rgb_image(data.lrx8, bands, 'LR x8');

    % 5. 展示 GT
    subplot(2, 5, base_idx + 5);
    if isfield(data, 'gt')
        imshow(label2rgb(data.gt, 'jet', 'k', 'shuffle'));
        title('Ground Truth');
    else
        title('GT not found');
    end
end

%% 辅助函数：提取波段并归一化显示
function show_rgb_image(img, bands, title_str)
    [h, w, c] = size(img);

    % 检查通道数是否足够
    current_bands = bands;
    if c < max(bands)
        % 如果通道数不足，尝试使用前3个通道，或者重复单通道
        if c >= 3
            current_bands = [1, 2, 3];
        else
            current_bands = [1, 1, 1];
        end
        % 仅在第一次遇到时警告，避免刷屏 (这里简化处理，每次都检查)
        % warning('Image channels (%d) less than required bands. Using bands: %s', c, mat2str(current_bands));
    end

    % 提取 RGB 波段
    rgb = img(:, :, current_bands);

    % 转换为 double 进行归一化处理 (仅用于显示增强)
    rgb = double(rgb);
    min_val = min(rgb(:));
    max_val = max(rgb(:));

    if max_val > min_val
        rgb_disp = (rgb - min_val) / (max_val - min_val);
    else
        rgb_disp = rgb;
    end

    imshow(rgb_disp);
    title(title_str);
    xlabel(sprintf('%dx%d', w, h)); % 显示尺寸
end
