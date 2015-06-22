Blablabla

	const vector<Blob<Dtype>*>& bottom 
	/*
	the input to the conv layer
	it is a vector that stores blobs
	one blob contains one or more images
	bottom.size()			how many blobs are in there? This is equal to the batch size
	bottom[i]->cpu_data()	the content of a specific blob
	*/


	void ConvolutionLayer<Dtype>::Forward_cpu(const vector<Blob<Dtype>*>& bottom,
		  const vector<Blob<Dtype>*>& top) {
		  
	  const Dtype* weight = this->blobs_[0]->cpu_data();  // the layer's weight blob (= the filters)
	  
	  for (int i = 0; i < bottom.size(); ++i) {  // for each data blob stored in the input blob vector
		const Dtype* bottom_data = bottom[i]->cpu_data();  // we don't want to modify the input data (hence, not mutable_cpu_data)
		Dtype* top_data = top[i]->mutable_cpu_data();  // we want to modify the 0-initialized output
		
		for (int n = 0; n < this->num_; ++n) {  // for each of the input channels
		  
		  this->forward_cpu_gemm(  // do a matrix multiplication of 
				bottom_data + bottom[i]->offset(n),  // the input data
				weight,
				top_data + top[i]->offset(n)
				);
			  
		  if (this->bias_term_) {
			const Dtype* bias = this->blobs_[1]->cpu_data();
			this->forward_cpu_bias(top_data + top[i]->offset(n), bias);
		  }
		}
	  }
	}


	void BaseConvolutionLayer<Dtype>::forward_cpu_gemm(const Dtype* input,
		const Dtype* weights, Dtype* output, bool skip_im2col) {
	  const Dtype* col_buff = input;
	  if (!is_1x1_) {
		if (!skip_im2col) {
		  conv_im2col_cpu(input, col_buffer_.mutable_cpu_data());
		}
		col_buff = col_buffer_.cpu_data();
	  }
	  for (int g = 0; g < group_; ++g) {
		caffe_cpu_gemm<Dtype>(CblasNoTrans, CblasNoTrans, conv_out_channels_ /
			group_, conv_out_spatial_dim_, kernel_dim_ / group_,
			(Dtype)1., weights + weight_offset_ * g, col_buff + col_offset_ * g,
			(Dtype)0., output + output_offset_ * g);
	  }
	}


	void im2col_cpu(const Dtype* data_im, const int channels,
		const int height, const int width, const int kernel_h, const int kernel_w,
		const int pad_h, const int pad_w,
		const int stride_h, const int stride_w,
		Dtype* data_col) {
	  int height_col = (height + 2 * pad_h - kernel_h) / stride_h + 1;
	  int width_col = (width + 2 * pad_w - kernel_w) / stride_w + 1;
	  int channels_col = channels * kernel_h * kernel_w;
	  for (int c = 0; c < channels_col; ++c) {
		int w_offset = c % kernel_w;
		int h_offset = (c / kernel_w) % kernel_h;
		int c_im = c / kernel_h / kernel_w;
		for (int h = 0; h < height_col; ++h) {
		  for (int w = 0; w < width_col; ++w) {
			int h_pad = h * stride_h - pad_h + h_offset;
			int w_pad = w * stride_w - pad_w + w_offset;
			if (h_pad >= 0 && h_pad < height && w_pad >= 0 && w_pad < width)
			  data_col[(c * height_col + h) * width_col + w] =
				data_im[(c_im * height + h_pad) * width + w_pad];
			else
			  data_col[(c * height_col + h) * width_col + w] = 0;
		  }
		}
	  }
	}