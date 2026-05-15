clc; clear; close all;

%% 参数设置
test_split_width = 256; % 左侧用于测试的宽度
test_patch_size = 256;  % 测试集裁剪尺寸
train_patch_size = 128; % 训练集裁剪尺寸
overlap_ratio = 0.5;    % 训练集重叠率 (50%)

% 路径设置
data_path = 'Pavia.mat';
gt_path = 'Pavia_gt.mat';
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
    pavia = data_struct.(names{1});
    fprintf('Loaded Pavia data size: %s\n', mat2str(size(pavia)));
else
    error('Pavia.mat not found!');
end

if exist(gt_path, 'file')
    gt_struct = load(gt_path);
    names_gt = fieldnames(gt_struct);
    pavia_gt = gt_struct.(names_gt{1});
    fprintf('Loaded Pavia GT size: %s\n', mat2str(size(pavia_gt)));
else
    error('Pavia_gt.mat not found!');
end

%% 2. 归一化
fprintf('Normalizing data...\n');
pavia = double(pavia);
max_val = max(pavia(:));
if max_val > 0
    pavia = pavia / max_val;
end

%% 3. 划分测试集和训练集区域
[H, W, C] = size(pavia);

if W < test_split_width
    error('Image width (%d) is smaller than test split width (%d).', W, test_split_width);
end

% 左侧为测试集
test_region = pavia(:, 1:test_split_width, :);
test_gt_region = pavia_gt(:, 1:test_split_width);

% 右侧为训练集
train_region = pavia(:, test_split_width+1:end, :);
train_gt_region = pavia_gt(:, test_split_width+1:end);

%% 4. 生成测试集
% 裁切 256*256, 不重叠 (stride = patch_size)
fprintf('Generating test data...\n');
test_stride = test_patch_size; 
generate_patches(test_region, test_gt_region, test_patch_size, test_stride, save_dir_test, 'Pavia_test');

%% 5. 生成训练集
% 裁切 128*128, 50% 重叠
fprintf('Generating training data...\n');
train_stride = floor(train_patch_size * (1 - overlap_ratio));
generate_patches(train_region, train_gt_region, train_patch_size, train_stride, save_dir_train, 'Pavia_train');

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
            
            % 转换为 single 格式 (参考 crop_image.m)
            hr = single(hr);
            lrx2 = single(lrx2);
            lrx4 = single(lrx4);
            lrx8 = single(lrx8);
            
            % 构造保存路径
            save_path = fullfile(save_dir, sprintf('%s_%d.mat', file_prefix, count));
            
            % 保存变量
            save(save_path, 'hr', 'lrx2', 'lrx4', 'lrx8', 'gt');
            
            count = count + 1;
        end
    end
    fprintf('Generated %d patches in %s\n', count-1, save_dir);
end
