function plot_cats_dogs_verified(root)
% Aggregated results from the audited chapter16_materials_lite package.
% No image files, model training, or feature extraction are required.
data=fullfile(root,'code','matlab','chapter16_data');
out=fullfile(root,'figures','chapters');
if ~isfolder(out), mkdir(out); end
models=["CNN SVM","CNN ellipsoid","CNN augmented","CNN augmented ellipsoid"];
names=["普通 SVM","椭球 SVM","增强 SVM","增强椭球 SVM"];
keys=["clean","noise","blur","occlusion","noise_low","noise_high", ...
    "blur_low","blur_high","occlusion_low","occlusion_high","mixed","jpeg"];
labels=["原图","中噪声","中模糊","中遮挡","低噪声","高噪声", ...
    "轻模糊","重模糊","轻遮挡","重遮挡","混合","JPEG"];
colors=[.24 .40 .55;.18 .49 .46;.85 .59 .23;.70 .31 .22];
T=readtable(fullfile(data,'accuracy.csv'),'TextType','string');
C=readtable(fullfile(data,'confusion.csv'),'TextType','string');
M=zeros(4,12);
assert(height(T)==48 && height(C)==4);
for i=1:4
    for j=1:12
        ix=T.model==models(i) & T.condition==keys(j);
        assert(nnz(ix)==1);
        M(i,j)=100*T.balanced_accuracy(ix);
    end
    ix=C.model==models(i);
    assert(nnz(ix)==1);
    assert(C.cat_as_cat(ix)+C.cat_as_dog(ix)==2500);
    assert(C.dog_as_cat(ix)+C.dog_as_dog(ix)==2500);
    assert(abs(M(i,1)-100*(C.cat_as_cat(ix)+C.dog_as_dog(ix))/5000)<1e-9);
end

f=canvas(23,9); a=axes(f);
imagesc(a,M,[50 100]); colormap(a,parula); colorbar(a);
set(a,'XTick',1:12,'XTickLabel',labels,'XTickLabelRotation',30, ...
    'YTick',1:4,'YTickLabel',names);
for i=1:4
    for j=1:12
        c='k'; if M(i,j)<68, c='w'; end
        text(a,j,i,sprintf('%.2f',M(i,j)), ...
            'HorizontalAlignment','center','Color',c,'FontSize',9);
    end
end
title(a,'十二种条件的平衡准确率（%）');
finish(f,out,'16_conditions');

f=canvas(23,7); t=tiledlayout(f,1,4,'TileSpacing','compact','Padding','compact');
for i=1:4
    ix=C.model==models(i);
    Q=[C.cat_as_cat(ix),C.cat_as_dog(ix);C.dog_as_cat(ix),C.dog_as_dog(ix)];
    a=nexttile(t); imagesc(a,Q,[0 2500]); colormap(a,parula); axis(a,'square');
    set(a,'XTick',1:2,'XTickLabel',{'猫','狗'},'YTick',1:2,'YTickLabel',{'猫','狗'});
    xlabel(a,'预测类别'); ylabel(a,'真实类别'); title(a,names(i));
    for r=1:2
        for c=1:2
            tc='k'; if Q(r,c)<1250, tc='w'; end
            text(a,c,r,num2str(Q(r,c)),'HorizontalAlignment','center','Color',tc);
        end
    end
end
finish(f,out,'16_confusion');

% Exact ROC step vertices: (false positives, true positives).
% Only collinear points are omitted; verify area against audited AUC.
R=readtable(fullfile(data,'roc_vertices.csv'),'TextType','string');
f=canvas(17,8); t=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
for j=1:2
    a=nexttile(t); hold(a,'on');
    for i=1:4
        q=R(R.model==models(i),:);
        x=reshape([q.fp q.fp].',[],1);
        prev=[0;q.tp(1:end-1)];
        y=reshape([prev q.tp].',[],1);
        x=[0;x;2500]/2500; y=[0;y;1*2500]/2500;
        ai=C.roc_auc(C.model==models(i));
        assert(abs(trapz(x,y)-ai)<1e-9,'ROC AUC mismatch');
        plot(a,x,y,'Color',colors(i,:),'LineWidth',1.5, ...
            'DisplayName',sprintf('%s (%.6f)',names(i),ai));
    end
    plot(a,[0 1],[0 1],'k--','HandleVisibility','off');
    xlabel(a,'假阳性率'); ylabel(a,'真阳性率'); grid(a,'on');
    if j==1
        xlim(a,[0 1]); ylim(a,[0 1]); title(a,'完整 ROC');
    else
        xlim(a,[0 .05]); ylim(a,[.8 1]); title(a,'左上角局部');
    end
    if j==1, legend(a,'Location','southeast','FontSize',7); end
end
finish(f,out,'16_roc');

f=canvas(22,8); t=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
cols={[1 5 2 6],[1 7 3 8],[1 9 4 10]};
levels={[0 10 20 40],[0 1 2 4],[0 .1875 .375 .5625]};
xl=["噪声标准差","模糊归一化半径","遮挡边长比例"];
for j=1:3
    a=nexttile(t); hold(a,'on');
    for i=1:4
        plot(a,levels{j},M(i,cols{j}),'-o','Color',colors(i,:), ...
            'LineWidth',1.4,'DisplayName',names(i));
    end
    xlabel(a,xl(j)); ylabel(a,'平衡准确率（%）'); ylim(a,[45 101]); grid(a,'on');
    if j==1, legend(a,'Location','southwest','FontSize',8); end
end
finish(f,out,'16_severity');

G=readtable(fullfile(data,'generations.csv'));
f=canvas(16,8); a=axes(f); hold(a,'on');
plot(a,G.generation,100*G.ordinary,'-o','Color',colors(1,:),'LineWidth',1.8);
plot(a,G.generation,100*G.robust,'-s','Color',colors(2,:),'LineWidth',1.8);
set(a,'XTick',1:5); xlabel(a,'实验代次'); ylabel(a,'原图平衡准确率（%）');
ylim(a,[45 102]); grid(a,'on'); legend(a,{'普通基线','各代鲁棒方法'},'Location','northwest');
title(a,'五代整体管线对照，不是单因素试验');
finish(f,out,'16_generations');

P=readtable(fullfile(data,'paired.csv'),'TextType','string');
f=canvas(22,10); a=axes(f); hold(a,'on');
groupKeys=["clean","medium","extra"]; groupNames=["原图","中等","额外"];
labs=strings(height(P),1);
for j=1:height(P)
    i=find(models==P.model(j),1); k=find(models==P.baseline(j),1);
    g=find(groupKeys==P.group(j),1);
    labs(j)=names(i)+" - "+names(k)+" | "+groupNames(g);
    line(a,[P.ci_low_pp(j) P.ci_high_pp(j)],[j j],'Color',colors(i,:),'LineWidth',1.5);
    plot(a,P.difference_pp(j),j,'o','MarkerFaceColor',colors(i,:),'Color',colors(i,:));
end
xline(a,0,'k--'); set(a,'YTick',1:height(P),'YTickLabel',labs,'YDir','reverse');
xlabel(a,'平衡准确率差（百分点）'); grid(a,'on'); title(a,'95% 配对区间（未校正多重比较）');
finish(f,out,'16_paired');
end

function f=canvas(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h]);
set(f,'DefaultAxesFontName',ml_chinese_font(),'DefaultTextFontName',ml_chinese_font(), ...
    'DefaultAxesFontSize',10);
end

function finish(f,out,id)
set(findall(f,'-property','FontName'),'FontName',ml_chinese_font());
exportgraphics(f,fullfile(out,[id '.pdf']),'ContentType','vector','BackgroundColor','white');
savefig(f,fullfile(out,[id '.fig'])); close(f);
end
