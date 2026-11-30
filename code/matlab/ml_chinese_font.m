function name=ml_chinese_font()
% Require an installed Chinese-capable family instead of silent fallback.
persistent selected
if isempty(selected)
    available=listfonts;
    candidates={'Noto Sans CJK SC','Noto Sans SC','Source Han Sans SC','PingFang SC','Heiti SC','Microsoft YaHei','SimHei','SimSun'};
    for i=1:numel(candidates)
        j=find(strcmpi(available,candidates{i}),1);
        if ~isempty(j), selected=available{j}; break; end
    end
    assert(~isempty(selected),'No supported Chinese font found. Install Noto Sans CJK SC and restart MATLAB.');
    fprintf('Chinese figure font: %s\n',selected);
end
name=selected;
end
