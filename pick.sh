for file in $(ls -1 *.wav | shuf); do
    while true; do 
	echo "play $file"
	paplay $file
	echo "(g)ut (s)chlecht (n)ochmal (i)gnore"
	input=
	read -rsn1 input
	case $input in
		i)
			mv $file ignored
			break
			;;
		s)
			mv $file schlecht
			break
			;;
		g)
			mv $file gut
			break
			;;
		r)
			rm $file
			break
			;;
		n)	
			continue
			;;
        esac
    done
done
