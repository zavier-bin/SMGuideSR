clc; clear; close all;

%% 参数设置
test_split_height = 256; % 上方用于测试的高度 (Top 256 pixels)
test_patch_size = 256;   % 测试集裁剪尺寸 (保持与 split height 一致或根据需求调整)
train_patch_size = 64;   % 训练集裁剪尺寸
overlap_ratio = 0.5;     % 训练集重叠率

% 路径设置
data_path = 'Houston18.mat';
gt_path = 'Houston18_GT.mat';
save_dir_test = './test/';
save_dir_train = './train/';

% 创建文件夹
if ~exist(save_dir_test, 'dir'), mkdir(save_dir_test); end
if ~exist(save_dir_train, 'dir'), mkdir(save_dir_train); end

%% 1. 读取数据
fprintf('Loading data...\n');
if exist(data_path, 'file')
    data_struct = load(data_path);
    names = fieldnames(data_struct);
    img_data = data_struct.(names{1});
    fprintf('Loaded Houston18 data size: %s\n', mat2str(size(img_data)));
else
    error('Houston18.mat not found!');
end

if exist(gt_path, 'file')
    gt_struct = load(gt_path);
    names_gt = fieldnames(gt_struct);
    gt_data = gt_struct.(names_gt{1});
    fprintf('Loaded Houston18 GT size: %s\n', mat2str(size(gt_data)));
else
    error('Houston18_GT.mat not found!');
end

%% 2. 归一化
fprintf('Normalizing data...\n');
img_data = double(img_data);
max_val = max(img_data(:));
if max_val > 0
    img_data = img_data / max_val;
end

%% 3. 划分测试集和训练集区域 (Top 256 pixels as Test)
[H, W, C] = size(img_data);

if H < test_split_height
    error('Image height (%d) is smaller than test split height (%d).', H, test_split_height);
end

% 上方为测试集
test_region = img_data(1:test_split_height, :, :);
test_gt_region = gt_data(1:test_split_height, :);

% 下方为训练集
train_region = img_data(test_split_height+1:end, :, :);
train_gt_region = gt_data(test_split_height+1:end, :);

fprintf('Test region size: %s\n', mat2str(size(test_region)));
fprintf('Train region size: %s\n', mat2str(size(train_region)));

%% 4. 生成测试集
% 裁切, 不重叠 (stride = patch_size)
fprintf('Generating test data...\n');
test_stride = test_patch_size;
generate_patches(test_region, test_gt_region, test_patch_size, test_stride, save_dir_test, 'Houston18_test');

%% 5. 生成训练集
% 裁切, 50% 重叠
fprintf('Generating training data...\n');
train_stride = floor(train_patch_size * (1 - overlap_ratio));
generate_patches(train_region, train_gt_region, train_patch_size, train_stride, save_dir_train, 'Houston18_train');

fprintf('All done.\n');

%% 辅助函数：生成并保存 Patch
function generate_patches(img, gt_full, patch_size, stride, save_dir, file_prefix)
    [H, W, ~] = size(img);

    % 计算起始坐标
    row_indices = 1:stride:(H - patch_size + 1);
    col_indices = 1:stride:(W - patch_size + 1);

    count = 1;

    for r = row_indices
        for c = col_indices
            % 裁剪坐标
            r_end = r + patch_size - 1;
            c_end = c + patch_size - 1;

            % 裁剪 HR 和 GT
            hr = img(r:r_end, c:c_end, :);
            gt = gt_full(r:r_end, c:c_end);

            % 生成 LR (Bicubic 下采样)
            lrx2 = imresize(hr, 1/2);
            lrx4 = imresize(hr, 1/4);
            lrx8 = imresize(hr, 1/8);

            % 保存
            save_name = sprintf('%s_%d.mat', file_prefix, count);
            save_path = fullfile(save_dir, save_name);

            % 为了节省空间，可以只保存需要的变量
            save(save_path, 'hr', 'lrx2', 'lrx4', 'lrx8', 'gt');

            count = count + 1;
        end
    end
    fprintf('Saved %d patches to %s\n', count-1, save_dir);
end
