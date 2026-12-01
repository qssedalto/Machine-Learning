function plot_cats_dogs_results(root)
% Recorded local results, not a new run or hardware benchmark.
out = fullfile(root,'figures','chapters');
if ~isfolder(out), mkdir(out); end
names = {'普通 SVM','椭球 SVM','增强 SVM','增强椭球 SVM'};
A = 100 * [
    .9856 .8752666666666666 .86135 .6366
    .9816 .8832666666666666 .85495 .5502
    .9810 .9032 .869575 .5720
    .9808 .9029333333333334 .868625 .5688
];
colors = [.24 .40 .55; .18 .49 .46; .85 .59 .23; .70 .31 .22];

% All percentages use balanced accuracy, not training accuracy.
f = canvas(19,9);
a = axes(f);
b = bar(a,A,'grouped'); hold(a,'on');
for j=1:numel(b)
    b(j).FaceColor=colors(j,:);
    b(j).EdgeColor='none';
end
set(a,'XTick',1:4,'XTickLabel',names);
ylabel(a,'平衡准确率（%）'); ylim(a,[0 108]);
legend(a,{'原图','中等扰动均值','额外扰动均值','最差条件'}, ...
    'Location','southoutside','NumColumns',2);
grid(a,'on'); title(a,'四种模型在 Kaggle 测试集上的表现');
finish(f,out,'16_accuracy');

% Clean-image errors and loss relative to clean performance.
f = canvas(19,8);
t = tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
a=nexttile(t);
bar(a,100-A(:,1),'FaceColor',colors(1,:));
set(a,'XTick',1:4,'XTickLabel',names,'XTickLabelRotation',18);
ylabel(a,'错误率（%）'); ylim(a,[0 2.4]); grid(a,'on');
for j=1:4
    text(a,j,100-A(j,1)+.06,sprintf('%.2f%%',100-A(j,1)), ...
        'HorizontalAlignment','center');
end
title(a,'原图错误率');
a=nexttile(t);
b=bar(a,A(:,1)-A(:,2:4),'grouped');
for j=1:3, b(j).FaceColor=colors(j+1,:); end
set(a,'XTick',1:4,'XTickLabel',names,'XTickLabelRotation',18);
ylabel(a,'下降幅度（百分点）'); grid(a,'on');
legend(a,{'中等扰动','额外扰动','最差条件'}, ...
    'Location','northwest');
title(a,'相对原图的准确率下降');
finish(f,out,'16_errors');

% Measured M4 run: 5000 images, eight views per image.
% Inference includes transfers; wait is NOT CPU utilization.
elapsed=90.90; infer=90.64; wait=0.19;
other=max(0,elapsed-infer-wait);
f=canvas(19,8);
t=tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
a=nexttile(t);
b=barh(a,[infer wait other],'FaceColor','flat');
b.CData=colors(1:3,:);
set(a,'YTick',1:3,'YTickLabel',{'推理及传输','等待预处理','其他'});
xlabel(a,'时间（秒）'); xlim(a,[0 100]); grid(a,'on');
title(a,{'40000 个图像版本：90.90 秒', ...
    '推理及传输 90.64 秒；等待 0.19 秒'});
for j=1:3
    v=[infer wait other];
    text(a,v(j)+.8,j,sprintf('%.2f',v(j)));
end
a=nexttile(t);
folds=[36 34 33 33 35];
bar(a,folds,'FaceColor',colors(2,:));
set(a,'XTick',1:5); xlabel(a,'交叉验证折数');
ylabel(a,'时间（秒）'); ylim(a,[0 42]); grid(a,'on');
for j=1:5
    text(a,j,folds(j)+.8,num2str(folds(j)), ...
        'HorizontalAlignment','center');
end
title(a,'五折验证耗时（日志取整）');
finish(f,out,'16_m4_timing');

% Optional detailed results copied from the original local CSV.
detail=fullfile(root,'figures','chapters','16_conditions.csv');
if isfile(detail)
    T=readtable(detail,'TextType','string');
    models=["CNN SVM","CNN ellipsoid","CNN augmented","CNN augmented ellipsoid"];
    keys=["clean","noise","blur","occlusion","noise_low","noise_high", ...
        "blur_low","blur_high","occlusion_low","occlusion_high","mixed","jpeg"];
    labels={'原图','噪声','模糊','遮挡','低噪声','高噪声', ...
        '轻模糊','重模糊','轻遮挡','重遮挡','混合','JPEG'};
    M=zeros(4,12);
    for i=1:4
        for j=1:12
            rows=T.model==models(i) & T.condition==keys(j);
            assert(nnz(rows)==1,'Missing or duplicate condition');
            M(i,j)=100*T.balanced_accuracy(rows);
        end
    end
    f=canvas(23,10); a=axes(f);
    imagesc(a,M,[0 100]); colormap(a,parula); colorbar(a);
    set(a,'XTick',1:12,'XTickLabel',labels,'XTickLabelRotation',30, ...
        'YTick',1:4,'YTickLabel',names);
    for i=1:4
        for j=1:12
            c='k'; if M(i,j)<50, c='w'; end
            text(a,j,i,sprintf('%.1f',M(i,j)), ...
                'HorizontalAlignment','center','Color',c,'FontSize',8);
        end
    end
    title(a,'各图像条件的平衡准确率（%）');
    finish(f,out,'16_conditions');
end
end

function f=canvas(w,h)
f=figure('Visible','off','Color','w','Units','centimeters', ...
    'Position',[2 2 w h]);
set(f,'DefaultAxesFontName',ml_chinese_font(), ...
    'DefaultTextFontName',ml_chinese_font(),'DefaultAxesFontSize',10);
end

function finish(f,out,id)
set(findall(f,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(f,fullfile(out,[id '.pdf']), ...
    'ContentType','vector','BackgroundColor','white');
savefig(f,fullfile(out,[id '.fig']));
close(f);
end
