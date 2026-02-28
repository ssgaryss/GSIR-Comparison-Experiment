# Synthetic4Relight dataset
root_dir="../autodl-tmp/dataset/Synthetic4Relight/"
output_dir="../autodl-tmp/output/"
env_dir="../autodl-tmp/dataset/Environment_Maps/high_res_envmaps_2k"
# list="chair air_baloons hotdog jugs"
list="air_baloons"
data="Synthetic4Relight"
env_map_list="sunset snow forest night"


for i in $list; do

    python train.py \
        -m ${output_dir}${data}/${i}/ \
        -s ${root_dir}${i}/ \
        --iterations 30000 \
        --eval

    python baking.py \
        -m ${output_dir}${data}/${i}/ \
        --checkpoint ${output_dir}${data}/${i}/chkpnt30000.pth \
        --bound 1.5 \
        --occlu_res 128 \
        --occlusion 0.25

    python train.py \
        -m ${output_dir}${data}/${i}/ \
        -s ${root_dir}${i}/ \
        --start_checkpoint ${output_dir}${data}/${i}/chkpnt30000.pth \
        --iterations 35000 \
        --eval \
        --gamma \
        --indirect \
        --metallic

    # NVS
    python render.py \
        -m ${output_dir}${data}/${i} \
        -s ${root_dir}${i}/ \
        --checkpoint ${output_dir}${data}/${i}/chkpnt35000.pth \
        --eval \
        --skip_train \
        --pbr \
        --gamma \
        --indirect

    # # Normal
    # python normal_eval.py \
    #     --gt_dir ${root_dir}${i}/ \
    #     --output_dir ${output_dir}${data}/${i}/test/ours_None

    # # Albedo
    # python render.py \
    #     -m ${output_dir}${data}/${i} \
    #     -s ${root_dir}${i}/ \
    #     --checkpoint ${output_dir}${data}/${i}/chkpnt35000.pth \
    #     --eval \
    #     --skip_train \
    #     --brdf_eval

    # # Relighting
    # for j in $env_map_list; do
    #     python relight.py \
    #         -m ${output_dir}${data}/${i} \
    #         -s ${root_dir}${i}/ \
    #         --checkpoint ${output_dir}${data}/${i}/chkpnt35000.pth \
    #         --hdri ${env_dir}/${j}.hdr \
    #         --eval \
    #         --gamma
    # done

    # python relight_eval.py \
    #     --output_dir ${output_dir}${data}/${i}/test/ours_None/relight/ \
    #     --gt_dir ${root_dir}${i}/

done