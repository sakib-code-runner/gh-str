#!/bin/bash

read -p "enter start cord: " start
read -p "enter end cord: " end
read -p "enter text: " text

mkdir -p data

for i in $(seq $start $end)
do
  num=$(printf "%02d" $i)
  echo "$text" > "data/$num.txt"
  echo "Banailam: data/$num.txt"
done

echo "Hoye gese! $start theke $end porjonto banano hoise!"
